// 05 · Clustering: groups with no labels, in depth. Distance and why scaling
// matters, k-means by hand (assign → move → repeat), inertia and the elbow,
// silhouette, k-means++ and restarts, where k-means fails (moons, uneven
// sizes), DBSCAN with noise, hierarchical clustering and its dendrogram,
// Gaussian mixtures (soft groups), clustering texts in AI work, then ten
// interview questions with model answers and five practice exercises.
//
// Drawn as flat 2D diagrams: one small set of 9 app users on a real scatter,
// used all the way through, plus make_moons / make_blobs clouds. Every output
// below was printed by Python 3.11 with NumPy 1.25.2, scikit-learn 1.3.0 and
// SciPy 1.11.3 (run, not typed); the snippets ran in this order, and the
// coloured dots are the labels those runs returned.
// The practice solutions (part 12) ran later with Python 3.13, NumPy 2.5.5,
// scikit-learn 1.10.0; their answers are printed under them.

import type { Lesson } from '../types';
import { bar, code as codeBox, col, output, plane, row, table, type Tone } from '../views';

type XY = [number, number];
type PlaneSpec = Parameters<typeof plane>[0];

// ---------------------------------------------------------------- data
/** 9 app users: hours per week reading (x) and watching video (y). No label column. */
const USERS: XY[] = [[1, 2], [2, 1], [2, 3], [6, 8], [7, 9], [8, 8], [8, 2], [9, 1], [9, 3]];
/** The 3 groups, by colour everywhere in this lesson: light users amber,
 *  heavy users teal, readers indigo (the plain dot colour). */
const LIGHT: Tone = 'a', HEAVY: Tone = 'keep', READ: Tone = '';
const GROUP: Tone[] = [LIGHT, LIGHT, LIGHT, HEAVY, HEAVY, HEAVY, READ, READ, READ];

// ---------------------------------------------------------------- GENERATED: snippets (each ran, in this order) + real outputs
const parts: [key: string, head: string, src: string][] = [
  ["data", "# 1. data: 9 users, no labels", `import numpy as np
# hours per week: reading (x), video (y)
X = np.array([[1, 2], [2, 1], [2, 3],
              [6, 8], [7, 9], [8, 8],
              [8, 2], [9, 1], [9, 3]])
print(X.shape)
a, b = X[0], X[6]
print(np.sqrt(((a - b) ** 2).sum()))
print(round(np.linalg.norm(X[0] - X[1]), 2))`],
  ["scale", "# 2. scaling: one unit for every column", `from sklearn.cluster import KMeans
from sklearn.preprocessing import (
    StandardScaler)
Xmin = X * [1, 60]        # video in minutes
d = np.linalg.norm
print(round(d(Xmin[0] - Xmin[1]), 1))
print(round(d(Xmin[0] - Xmin[6]), 1))
km = KMeans(3, n_init=10, random_state=0)
print(km.fit(Xmin).labels_)
Xs = StandardScaler().fit_transform(Xmin)
print(km.fit(Xs).labels_)`],
  ["assign", "# 3. k-means by hand: assign", `C = X[[0, 1, 3]].astype(float)  # 3 starts
D = np.linalg.norm(X[:, None] - C, axis=2)
print(D.round(2))
labels = D.argmin(axis=1)
print(labels)`],
  ["move", "# 4. move the centres, then repeat", `C = np.array([X[labels == k].mean(axis=0)
              for k in range(3)])
print(C.round(2))
km = KMeans(3, init=X[[0, 1, 3]], n_init=1)
km.fit(X)
print(km.labels_, km.n_iter_)
print(km.cluster_centers_.round(2))
print(km.inertia_)`],
  ["k", "# 5. how many clusters?", `from sklearn.metrics import (
    silhouette_score, silhouette_samples)
for k in range(1, 7):
    km = KMeans(k, n_init=10, random_state=0)
    lab = km.fit_predict(X)
    sil = (silhouette_score(X, lab)
           if k > 1 else 0)
    print(k, round(km.inertia_, 2), round(sil, 3))
lab3 = KMeans(3, n_init=10,
              random_state=0).fit_predict(X)
print(silhouette_samples(X, lab3)[0].round(3))`],
  ["init", "# 6. start points: k-means++ and n_init", `for seed in [0, 1]:
    km = KMeans(3, init='random', n_init=1,
                random_state=seed).fit(X)
    print(seed, km.labels_, round(km.inertia_, 2))
km = KMeans(3, init='k-means++', n_init=10,
            random_state=0).fit(X)
print('++', km.labels_, round(km.inertia_, 2))`],
  ["fail", "# 7. where k-means fails", `from sklearn.datasets import (
    make_moons, make_blobs)
from sklearn.metrics import adjusted_rand_score
M, ym = make_moons(200, noise=0.06,
                   random_state=0)
km_m = KMeans(2, n_init=10,
              random_state=0).fit_predict(M)
print(round(adjusted_rand_score(ym, km_m), 2))
B, yb = make_blobs([150, 30],
                   centers=[[0, 0], [3.5, 0]],
                   cluster_std=[1.0, 0.3],
                   random_state=0)
km_b = KMeans(2, n_init=10,
              random_state=0).fit_predict(B)
print(np.bincount(km_b))
print(round(adjusted_rand_score(yb, km_b), 2))`],
  ["dbscan", "# 8. DBSCAN: dense regions + noise", `from sklearn.cluster import DBSCAN
U = np.vstack([X, [[4, 6]]])   # + 1 odd user
db = DBSCAN(eps=1.5, min_samples=3).fit(U)
print(db.labels_)
print(db.core_sample_indices_)
db_m = DBSCAN(eps=0.25,
              min_samples=5).fit_predict(M)
print(set(db_m))
print(round(adjusted_rand_score(ym, db_m), 2))`],
  ["tree", "# 9. hierarchical: merge the closest", `from scipy.cluster.hierarchy import linkage
from sklearn.cluster import (
    AgglomerativeClustering)
Z = linkage(X, method='average')
print(Z.round(2))
agg = AgglomerativeClustering(
    n_clusters=3, linkage='average')
print(agg.fit_predict(X))`],
  ["gmm", "# 10. Gaussian mixture: soft groups", `from sklearn.mixture import GaussianMixture
gm = GaussianMixture(2, random_state=0).fit(B)
print(np.bincount(gm.predict(B)))
print(gm.weights_.round(2))
new = [[1.5, 0], [2.5, 0], [3, 0]]
print(gm.predict_proba(new).round(2))
km = KMeans(2, n_init=10, random_state=0)
print(km.fit(B).predict(new))`],
  ["docs", "# 11. in AI: support tickets as text", `docs = ["refund for my order",
        "how do I get a refund",
        "How do I get a refund?!",
        "refund for a broken item",
        "reset my password",
        "password reset link expired",
        "forgot my password",
        "where is my parcel",
        "my parcel is late",
        "track my parcel"]`],
  ["ai", "# group texts by topic, find duplicates", `from sklearn.feature_extraction.text import (
    TfidfVectorizer)
from sklearn.metrics.pairwise import (
    cosine_similarity)
V = TfidfVectorizer().fit_transform(docs)
km = KMeans(3, n_init=10, random_state=0)
print(km.fit_predict(V))
S = cosine_similarity(V)
print(S[1, 2].round(2), S[7, 8].round(2))
near = km.transform(V).argmin(axis=0)
for i in near:
    print(i, docs[i])`],
  ["practice", "# 12. practice: solutions (each runs on its own)", `# P1. two distances by hand
import numpy as np
a, b = np.array([1, 2]), np.array([6, 8])
print("P1 euclidean", round(float(np.linalg.norm(a - b)), 2), "manhattan", int(np.abs(a - b).sum()))

# P2. move a centre by hand
group = np.array([[6, 8], [7, 9], [8, 8]])
print("P2 new centre", group.mean(axis=0).round(2))

# P3. elbow and silhouette on 3 blobs
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score, adjusted_rand_score
B, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=7)
for k in [2, 3, 4, 5]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(B)
    print("P3 k", k, "inertia", round(km.inertia_), "silhouette", round(float(silhouette_score(B, km.labels_)), 3))

# P4. DBSCAN: eps decides everything
M, m_true = make_moons(n_samples=300, noise=0.06, random_state=0)
for eps in [0.05, 0.2, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(M)
    print("P4 eps", eps, "clusters", len(set(lab) - {-1}), "noise points", int((lab == -1).sum()))

# P5. linkage: ward vs single on the moons
for link in ["ward", "single"]:
    lab = AgglomerativeClustering(n_clusters=2, linkage=link).fit_predict(M)
    print("P5", link, "agreement with the true moons (ARI)", round(adjusted_rand_score(m_true, lab), 2))`],
];
const OUT: Record<string, string> = {
  data: `(9, 2)
7.0
1.41`,
  scale: `60.0
7.0
[2 2 0 1 1 1 2 2 0]
[2 2 2 0 0 0 1 1 1]`,
  assign: `[[0.   1.41 7.81]
 [1.41 0.   8.06]
 [1.41 2.   6.4 ]
 [7.81 8.06 0.  ]
 [9.22 9.43 1.41]
 [9.22 9.22 2.  ]
 [7.   6.08 6.32]
 [8.06 7.   7.62]
 [8.06 7.28 5.83]]
[0 1 0 2 2 2 1 1 2]`,
  move: `[[1.5  2.5 ]
 [6.33 1.33]
 [7.5  7.  ]]
[0 0 0 2 2 2 1 1 1] 3
[[1.67 2.  ]
 [8.67 2.  ]
 [7.   8.33]]
8.0`,
  k: `1 168.44 0
2 72.33 0.526
3 8.0 0.759
4 6.33 0.532
5 4.67 0.31
6 3.0 0.098
0.817`,
  init: `0 [1 1 1 0 0 2 1 1 1] 79.83
1 [2 2 2 0 0 0 1 1 1] 8.0
++ [2 2 2 0 0 0 1 1 1] 8.0`,
  fail: `0.26
[135  45]
0.66`,
  dbscan: `[ 0  0  0  1  1  1  2  2  2 -1]
[0 4 6]
{0, 1}
1.0`,
  tree: `[[ 0.    1.    1.41  2.  ]
 [ 6.    7.    1.41  2.  ]
 [ 4.    5.    1.41  2.  ]
 [ 2.    9.    1.71  3.  ]
 [ 8.   10.    1.71  3.  ]
 [ 3.   11.    1.71  3.  ]
 [13.   14.    6.62  6.  ]
 [12.   15.    7.71  9.  ]]
[1 1 1 0 0 0 2 2 2]`,
  gmm: `[150  30]
[0.84 0.16]
[[1.   0.  ]
 [0.84 0.16]
 [0.01 0.99]]
[1 1 1]`,
  docs: ``,
  ai: `[2 2 2 2 0 0 0 1 1 1]
1.0 0.61
4 reset my password
7 where is my parcel
1 how do I get a refund`,
  practice: `P1 euclidean 7.81 manhattan 11
P2 new centre [7.   8.33]
P3 k 2 inertia 3088 silhouette 0.762
P3 k 3 inertia 367 silhouette 0.832
P3 k 4 inertia 321 silhouette 0.673
P3 k 5 inertia 278 silhouette 0.489
P4 eps 0.05 clusters 10 noise points 243
P4 eps 0.2 clusters 2 noise points 0
P4 eps 0.5 clusters 1 noise points 0
P5 ward agreement with the true moons (ARI) 0.3
P5 single agreement with the true moons (ARI) 1.0`,
};
/** make_moons(200, noise=0.06, random_state=0): x, y, KMeans label, DBSCAN label. */
const MOONS: [number, number, number, number][] = [[0.81,0.52,1,0],[1.62,-0.4,1,1],[-0.03,0.27,0,1],[-1.03,-0.1,0,0],[1.77,-0.18,1,1],[1.89,-0.05,1,1],[0.97,0.22,1,0],[0.89,-0.49,1,1],[0.89,0.36,1,0],[1.12,-0.54,1,1],[-0.36,0.81,0,0],[0.24,-0.24,0,1],[1.81,-0.14,1,1],[1.23,-0.39,1,1],[-0.82,0.66,0,0],[0.98,0.21,1,0],[0.55,0.89,0,0],[0.33,-0.3,1,1],[0.34,0.88,0,0],[-0.79,0.84,0,0],[1.94,0.01,1,1],[0.86,-0.47,1,1],[0.21,1.0,0,0],[1.29,-0.35,1,1],[-0.27,1.04,0,0],[0.24,-0.06,0,1],[1.86,-0.1,1,1],[1.88,0.04,1,1],[0.15,-0.07,0,1],[0.13,0.88,0,0],[0.89,0.53,1,0],[-0.24,0.81,0,0],[0.98,-0.46,1,1],[0.04,0.2,0,1],[0.76,0.68,1,0],[1.9,0.22,1,1],[0.44,-0.22,1,1],[0.96,0.09,1,0],[-0.84,0.53,0,0],[-0.05,0.37,0,1],[0.56,-0.43,1,1],[-0.43,0.86,0,0],[0.65,0.71,0,0],[0.11,0.06,0,1],[1.55,-0.34,1,1],[-0.36,0.96,0,0],[1.03,0.18,1,0],[-0.72,0.65,0,0],[0.16,-0.12,0,1],[0.88,-0.46,1,1],[-0.71,0.81,0,0],[0.34,-0.2,1,1],[2.0,0.04,1,1],[-0.89,0.06,0,0],[1.06,-0.5,1,1],[0.76,0.65,1,0],[0.54,0.72,0,0],[1.22,-0.48,1,1],[0.24,0.94,0,0],[-0.21,1.0,0,0],[0.33,-0.28,1,1],[-1.02,0.18,0,0],[1.77,-0.14,1,1],[0.88,0.52,1,0],[1.1,-0.46,1,1],[-1.09,0.24,0,0],[-0.16,1.02,0,0],[1.48,-0.38,1,1],[0.05,0.97,0,0],[-0.94,0.47,0,0],[0.66,-0.47,1,1],[-1.0,0.43,0,0],[0.43,-0.47,1,1],[-0.16,0.54,0,1],[0.81,-0.42,1,1],[-0.95,0.39,0,0],[0.06,0.18,0,1],[0.93,0.41,1,0],[0.6,0.79,0,0],[0.73,-0.35,1,1],[1.99,0.12,1,1],[-0.05,0.97,0,0],[0.64,-0.51,1,1],[2.01,0.46,1,1],[0.02,0.24,0,1],[-0.35,1.05,0,0],[0.94,0.04,1,0],[-0.35,0.96,0,0],[0.6,-0.4,1,1],[1.99,0.39,1,1],[0.36,0.93,0,0],[1.0,0.36,1,0],[1.99,0.25,1,1],[-0.67,0.77,0,0],[2.01,0.36,1,1],[1.78,-0.11,1,1],[1.74,-0.23,1,1],[0.42,-0.26,1,1],[-1.03,0.25,0,0],[0.06,0.07,0,1],[1.31,-0.6,1,1],[1.98,0.32,1,1],[0.04,1.09,0,0],[1.04,-0.03,1,0],[-0.88,0.34,0,0],[0.09,0.31,0,1],[-0.99,0.1,0,0],[-0.48,0.97,0,0],[1.55,-0.35,1,1],[0.23,0.88,0,0],[-0.59,0.8,0,0],[0.04,1.03,0,0],[-0.03,1.08,0,0],[-0.84,0.39,0,0],[0.93,0.37,1,0],[1.45,-0.52,1,1],[0.58,0.66,0,0],[1.95,0.14,1,1],[0.58,-0.4,1,1],[0.73,0.49,1,0],[0.87,0.56,1,0],[-0.69,0.56,0,0],[-0.04,0.33,0,1],[-0.02,0.99,0,0],[-0.08,0.41,0,1],[-0.8,0.69,0,0],[0.91,0.03,1,0],[0.19,0.05,0,1],[1.33,-0.39,1,1],[1.98,0.52,1,1],[1.0,0.29,1,0],[-0.54,0.75,0,0],[-1.02,0.47,0,0],[0.24,-0.16,0,1],[1.22,-0.39,1,1],[1.59,-0.16,1,1],[1.15,-0.39,1,1],[-1.02,0.21,0,0],[2.02,0.5,1,1],[0.88,0.4,1,0],[0.09,-0.0,0,1],[-0.01,0.48,0,1],[0.45,0.96,0,0],[-0.38,0.98,0,0],[-0.43,0.88,0,0],[1.02,0.07,1,0],[0.24,0.03,0,1],[1.34,-0.45,1,1],[0.26,1.03,0,0],[-0.01,0.23,0,1],[0.48,-0.37,1,1],[1.68,-0.37,1,1],[0.84,0.45,1,0],[0.34,0.9,0,0],[0.6,-0.35,1,1],[-0.19,0.96,0,0],[1.26,-0.47,1,1],[0.33,-0.16,1,1],[0.54,0.96,0,0],[0.65,0.78,0,0],[0.17,0.04,0,1],[1.12,-0.51,1,1],[0.61,0.84,0,0],[1.48,-0.32,1,1],[0.41,-0.39,1,1],[1.66,-0.08,1,1],[0.47,0.86,0,0],[0.69,-0.41,1,1],[1.56,-0.35,1,1],[0.94,-0.59,1,1],[0.62,0.85,0,0],[-1.09,0.03,0,0],[-0.92,0.53,0,0],[-0.74,0.5,0,0],[0.15,0.03,0,1],[0.94,-0.44,1,1],[1.82,0.42,1,1],[-0.67,0.68,0,0],[-0.73,0.59,0,0],[0.58,0.73,0,0],[1.48,-0.37,1,1],[-0.9,0.5,0,0],[1.93,0.19,1,1],[1.8,-0.29,1,1],[1.95,0.28,1,1],[0.34,0.99,0,0],[-0.15,0.88,0,0],[0.78,-0.53,1,1],[-0.88,0.37,0,0],[-0.63,0.79,0,0],[-0.93,0.39,0,0],[0.43,0.94,0,0],[0.81,0.52,1,0],[0.94,0.27,1,0],[-0.02,0.37,0,1],[-0.54,0.86,0,0],[1.86,0.24,1,1],[0.18,-0.01,0,1],[0.13,1.01,0,0],[1.61,-0.22,1,1]];
/** make_blobs([150, 30], ...): x, y, true group, KMeans label, GaussianMixture label. */
const BLOBS: [number, number, number, number, number][] = [[0.21,0.98,0,0,0],[3.73,-0.35,1,1,1],[-0.9,0.39,0,0,0],[-2.03,2.06,0,0,0],[1.87,0.91,0,1,0],[0.86,-0.65,0,0,0],[-1.61,-0.21,0,0,0],[0.69,0.69,0,0,0],[-0.6,-0.24,0,0,0],[0.95,-0.15,0,0,0],[1.49,-0.2,0,1,0],[0.4,-1.09,0,0,0],[2.95,-0.14,1,1,1],[-0.1,-0.66,0,0,0],[3.37,-0.08,1,1,1],[3.38,0.03,1,1,1],[-0.64,-2.22,0,0,0],[0.69,1.3,0,0,0],[-0.81,-1.73,0,0,0],[0.77,0.82,0,0,0],[0.62,-1.6,0,0,0],[-0.4,0.37,0,0,0],[-0.91,0.05,0,0,0],[2.97,0.14,1,1,1],[-0.04,-1.17,0,0,0],[0.86,-0.74,0,0,0],[3.49,-0.09,1,1,1],[0.49,-0.12,0,0,0],[-0.65,-0.39,0,0,0],[0.73,0.13,0,0,0],[-0.11,1.02,0,0,0],[0.47,-1.54,0,0,0],[-1.23,0.84,0,0,0],[-1.49,0.44,0,0,0],[0.52,-0.58,0,0,0],[-0.03,0.43,0,0,0],[-0.27,0.8,0,0,0],[3.48,-0.03,1,1,1],[-0.64,0.68,0,0,0],[0.3,1.33,0,0,0],[-0.1,0.41,0,0,0],[3.82,-0.14,1,1,1],[1.53,1.47,0,1,0],[-1.29,0.27,0,0,0],[-0.86,1.91,0,0,0],[-1.07,1.05,0,0,0],[0.79,-0.47,0,0,0],[-0.35,0.16,0,0,0],[1.13,-1.08,0,0,0],[-1.19,-0.51,0,0,0],[1.1,0.66,0,0,0],[3.72,-0.36,1,1,1],[0.38,-1.1,0,0,0],[1.96,0.39,0,1,0],[3.67,0.1,1,1,1],[3.39,0.05,1,1,1],[-0.5,1.93,0,0,0],[-0.64,-0.4,0,0,0],[0.4,-2.77,0,0,0],[3.3,-0.16,1,1,1],[-0.89,-1.98,0,0,0],[-1.17,1.94,0,0,0],[0.44,0.33,0,0,0],[0.14,-0.32,0,0,0],[-0.91,1.12,0,0,0],[-1.0,-1.54,0,0,0],[3.1,-0.4,1,1,1],[1.14,-1.24,0,0,0],[0.95,0.09,0,0,0],[-0.39,-0.3,0,0,0],[-0.51,-0.44,0,0,0],[-0.96,-0.35,0,0,0],[0.67,0.41,0,0,0],[3.16,-0.22,1,1,1],[0.16,0.23,0,0,0],[-0.74,1.54,0,0,0],[0.18,-0.4,0,0,0],[0.61,0.92,0,0,0],[0.4,-0.69,0,0,0],[-0.43,1.85,0,0,0],[-0.13,-0.3,0,0,0],[0.52,0.09,0,0,0],[-0.67,-0.36,0,0,0],[-0.51,-1.18,0,0,0],[-1.17,0.9,0,0,0],[3.29,0.28,1,1,1],[-0.46,0.48,0,0,0],[-0.94,-0.41,0,0,0],[0.05,-0.19,0,0,0],[-0.69,1.54,0,0,0],[-1.71,1.95,0,0,0],[-1.1,0.05,0,0,0],[0.36,0.71,0,0,0],[-0.02,-0.74,0,0,0],[-0.69,-0.15,0,0,0],[-1.15,-0.44,0,0,0],[1.18,-0.18,0,0,0],[3.29,-0.36,1,1,1],[-0.41,-0.75,0,0,0],[3.28,-0.24,1,1,1],[0.29,0.61,0,0,0],[3.15,-0.09,1,1,1],[3.27,-0.43,1,1,1],[-0.74,-0.83,0,0,0],[3.58,-0.27,1,1,1],[-1.27,0.97,0,0,0],[-1.94,0.19,0,0,0],[0.92,0.32,0,0,0],[-0.07,1.71,0,0,0],[-1.42,-0.49,0,0,0],[-0.6,-0.05,0,0,0],[-1.54,0.06,0,0,0],[0.76,0.12,0,0,0],[3.46,-0.2,1,1,1],[0.98,2.24,0,0,0],[-0.87,-0.58,0,0,0],[0.14,1.45,0,0,0],[0.1,0.58,0,0,0],[-1.25,0.78,0,0,0],[-0.14,1.14,0,0,0],[-1.58,0.61,0,0,0],[0.15,0.38,0,0,0],[3.11,0.5,1,1,1],[0.52,-0.17,0,0,0],[-0.67,0.03,0,0,0],[3.7,-0.14,1,1,1],[3.36,0.19,1,1,1],[3.46,0.32,1,1,1],[-0.73,-1.38,0,0,0],[1.49,-2.07,0,1,0],[-1.04,1.21,0,0,0],[3.45,0.68,1,1,1],[-0.63,-0.48,0,0,0],[2.3,-1.06,0,1,0],[-0.31,0.1,0,0,0],[1.76,0.4,0,1,0],[1.92,1.48,0,1,0],[-0.4,1.22,0,0,0],[2.7,0.18,1,1,1],[1.15,1.08,0,0,0],[-0.31,0.06,0,0,0],[1.23,1.2,0,0,0],[2.38,0.94,0,1,0],[3.29,0.5,1,1,1],[-0.8,-0.69,0,0,0],[1.88,-1.35,0,1,0],[2.16,1.34,0,1,0],[-1.63,0.46,0,0,0],[-0.31,-1.68,0,0,0],[0.28,-0.1,0,0,0],[2.27,-1.45,0,1,0],[-2.55,0.65,0,0,0],[0.91,0.32,0,0,0],[0.58,-0.21,0,0,0],[3.91,-0.21,1,1,1],[-0.37,-0.24,0,0,0],[-1.16,0.78,0,0,0],[-0.81,-1.47,0,0,0],[-0.46,0.02,0,0,0],[-0.02,0.38,0,0,0],[-0.54,0.42,0,0,0],[1.87,-0.98,0,1,0],[0.31,-0.85,0,0,0],[0.64,-1.62,0,0,0],[0.01,1.79,0,0,0],[-1.03,0.68,0,0,0],[3.71,-0.05,1,1,1],[0.07,0.3,0,0,0],[1.49,1.9,0,1,0],[-1.05,-1.42,0,0,0],[0.43,0.68,0,0,0],[-0.77,0.54,0,0,0],[1.19,0.32,0,0,0],[-1.32,-0.46,0,0,0],[0.95,-0.15,0,0,0],[-0.63,-0.36,0,0,0],[-0.35,-1.38,0,0,0],[0.17,0.64,0,0,0],[0.13,0.4,0,0,0],[2.26,-0.04,0,1,0]];
// ---------------------------------------------------------------- END GENERATED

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
const py = (key: string, label: string) => codeBox(src(key), 'python', label);

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const CL_QA = [
  card('1. What is clustering, and how is it different from classification?', 'Clustering groups rows that have no label column; nobody says what the groups are, so the model finds them from distance alone (step 1). Classification learns from labelled rows to predict a known label. The cluster numbers 0, 1, 2 are just names: run again and they can swap.'),
  card('2. Walk me through k-means.', 'Pick k start centres. Assign every row to its nearest centre (step 3), move each centre to the mean of its rows (step 4), repeat until nothing changes. On the 9 users it stopped after 3 rounds with inertia 8.0. It is fast and simple, but you must choose k.'),
  card('3. Why must you scale before k-means?', 'Distance adds up the columns, so the column with the biggest numbers wins. Writing hours as minutes turned a distance of 1.41 into 60.0 and the groups followed video alone (step 2). StandardScaler gives each column the same say.'),
  card('4. How do you choose k?', 'Plot inertia for several k and look for the elbow: here 72.3 at k = 2 drops to 8.0 at k = 3, then barely moves (step 5). Check the silhouette score too: 0.759 at k = 3 was the best. Then ask whether the groups make sense for the business.'),
  card('5. What are inertia and the silhouette score?', 'Inertia is the sum of squared distances from each row to its centre; it always falls as k grows, down to 0 at one row per cluster, so never pick k by the lowest inertia. Silhouette compares each row’s own cluster with the next nearest one: from −1 to 1, higher is better.'),
  card('6. Why k-means++ and n_init?', 'k-means only finds a local best, so bad start centres can get stuck: random seed 0 ended at inertia 79.83, seed 1 at 8.0 (step 6). k-means++ spreads the start centres out, and n_init runs several starts and keeps the lowest inertia.'),
  card('7. When does k-means fail?', 'It assumes round groups of similar size. On two moons it scored ARI 0.26; with groups of 150 and 30 it drew 135 / 45 (step 7). It also cannot mark outliers, and every row must join some cluster.'),
  card('8. How does DBSCAN work, and when would you use it?', 'A core point has at least min_samples neighbours within eps; clusters grow from core points, and points reached by none are noise, label −1 (step 8). Use it for odd shapes and when you want outliers flagged: it solved the moons, ARI 1.0. It needs no k, but eps must be tuned and it struggles when density varies.'),
  card('9. Hierarchical clustering vs a Gaussian mixture?', 'Hierarchical merges the two closest groups again and again; the dendrogram shows every level, and you cut where the merge distance jumps (1.71 → 6.62, step 9). A Gaussian mixture gives soft groups: each row gets a probability per cluster and clusters can have different sizes and shapes (weights 0.84 / 0.16, step 10).'),
  card('10. How do you check clusters, and use them in AI work?', 'With no labels: silhouette, stability across seeds, and looking at rows from each cluster. With some labels: adjusted Rand index (ARI). In AI work: cluster embeddings to find topics, remove near-duplicates (cosine 1.0 for tickets 1 and 2, step 11) and pick one example per cluster.'),
];

const CL_PRACTICE = [
  card('1. Two distances by hand', 'Points (1, 2) and (6, 8). Compute the Euclidean and the Manhattan distance on paper.'),
  card('2. Move a centre by hand', 'A cluster holds (6, 8), (7, 9) and (8, 8). Where does its centre move?'),
  card('3. Elbow and silhouette together', 'Fit k-means for k = 2 to 5 on three blobs. Where is the elbow in inertia, and which k has the best silhouette? Do they agree?'),
  card('4. DBSCAN: eps decides everything', 'On 300 moon points, try eps 0.05, 0.2 and 0.5 with min_samples=5. Count clusters and noise points each time. Which eps finds the two moons?'),
  card('5. Linkage matters', 'Hierarchical clustering with ward and with single linkage on the moons. Which one follows the curved shapes? Measure with ARI against the true moons.'),
  card('6. Say it out loud', 'Explain to a marketing manager, with no maths, how you would split 50,000 customers into groups, how you would pick the number of groups, and why the group numbers mean nothing on their own.', 'keep'),
];

// ---------------------------------------------------------------- drawing helpers
/** Pixel position of a data point, the same maths plane() uses. */
const mapper = (s: PlaneSpec) => {
  const u = s.unit ?? 44, uy = s.unitY ?? u, pl = s.padL ?? 18, pad = 18;
  return { u, X: (x: number) => pl + (x - s.x[0]) * u, Y: (y: number) => pad + (s.y[1] - y) * uy };
};
/** plane() plus extra SVG: `under` goes below the grid marks, `over` on top. */
function planeWith(s: PlaneSpec, under = '', over = ''): string {
  return plane(s).replace('role="img">', `role="img">${under}`).replace('</svg>', `${over}</svg>`);
}
const cls = (base: string, tone: Tone) => (tone ? `${base} t-${tone}` : base);

interface Centre { at: XY; tone: Tone; label?: string; side?: 'left' | 'right' | 'above' | 'below' }

/** The 9 users on reading (→) / video (↑) axes, with optional centres (squares),
 *  dashed links point → centre, and centre moves (arrows). */
function usersPlane(o: {
  tones: Tone[]; title: string; caption?: string; unit?: number;
  centres?: Centre[]; links?: [number, number][]; moves?: { from: XY; to: XY; tone: Tone }[];
  extra?: NonNullable<PlaneSpec['points']>; under?: (m: ReturnType<typeof mapper>) => string; labels?: boolean;
}): string {
  const s: PlaneSpec = {
    x: [0, 10], y: [0, 10], unit: o.unit ?? 26, step: 2, padL: 22, title: o.title, caption: o.caption,
    points: [
      ...USERS.map((p, i) => ({ at: p, tone: o.tones[i], label: o.labels === false ? undefined : String(i), side: (i === 1 ? 'below' : i === 4 ? 'above' : i % 3 === 0 ? 'left' : 'right') as 'right' | 'below' | 'above' })),
      ...(o.extra ?? []),
    ],
    arrows: o.moves?.map((m) => ({ from: m.from, to: m.to, tone: m.tone, dash: true })),
  };
  const m = mapper(s);
  let under = o.under?.(m) ?? '';
  o.links?.forEach(([i, c]) => {
    const p = USERS[i], q = o.centres![c].at;
    under += `<g class="${cls('ln', o.centres![c].tone)}"><line x1="${m.X(p[0])}" y1="${m.Y(p[1])}" x2="${m.X(q[0])}" y2="${m.Y(q[1])}"/></g>`;
  });
  let over = '';
  o.centres?.forEach((c) => {
    const x = m.X(c.at[0]), y = m.Y(c.at[1]);
    over += `<rect class="${cls('pp', c.tone)}" x="${x - 7}" y="${y - 7}" width="14" height="14" rx="2" style="stroke:var(--ink);stroke-width:2"/>`;
    if (c.label) {
      const [dx, dy, a] = c.side === 'left' ? [-12, 0, 'end'] : c.side === 'above' ? [0, -16, 'middle'] : c.side === 'below' ? [0, 17, 'middle'] : [12, 0, 'start'];
      over += `<text class="lb" x="${x + dx}" y="${y + dy}" text-anchor="${a}">${c.label}</text>`;
    }
  });
  return planeWith(s, under, over);
}

/** Many small dots (r = 2.5) on a plane: the moons and blobs clouds. */
function cloud(s: PlaneSpec, pts: [number, number, Tone][], over = ''): string {
  const m = mapper(s);
  const d = pts.map(([x, y, tone]) => `<circle class="${cls('pp', tone)}" cx="${m.X(x).toFixed(1)}" cy="${m.Y(y).toFixed(1)}" r="2.5"/>`).join('');
  // Made-up test data: the grid stays, the axes and their numbers go (they would sit on the dots).
  return planeWith(s, '', d + over).replace(/<text class="tk"[^>]*>[^<]*<\/text>/g, '').replace(/<line class="ax"[^>]*\/>/g, '');
}
const MOON_SPEC = (title: string, caption: string): PlaneSpec => ({ x: [-1.5, 2.5], y: [-1, 1.5], unit: 50, step: 0.5, padL: 30, title, caption });
const BLOB_SPEC = (title: string, caption?: string): PlaneSpec => ({ x: [-3, 5], y: [-3, 3], unit: 26, step: 1, padL: 22, title, caption });
const two = (a: Tone, b: Tone) => (k: number): Tone => (k === 0 ? a : k === 1 ? b : 'drop');

/** A dendrogram drawn from SciPy's linkage matrix Z (rows: a, b, height, size). */
function dendrogram(Z: [number, number, number, number][], n: number, tones: Tone[], cut: number, title: string, caption: string): string {
  const W = 340, H = 262, L = 34, R = 12, T = 12, B = 34, top = 8;
  const order: number[] = [];
  const walk = (id: number): void => { if (id < n) order.push(id); else { walk(Z[id - n][0]); walk(Z[id - n][1]); } };
  walk(n + Z.length - 1);
  const gx = (k: number) => L + 18 + (k * (W - L - R - 36)) / (n - 1);
  const gy = (h: number) => T + ((top - h) / top) * (H - T - B);
  const pos: Record<number, [number, number]> = {};
  const tone: Record<number, Tone | 'mix'> = {};
  order.forEach((id, k) => { pos[id] = [gx(k), 0]; tone[id] = tones[id]; });
  let g = '';
  for (let h = 0; h <= top; h += 2) g += `<line class="grid" x1="${L}" y1="${gy(h)}" x2="${W - R}" y2="${gy(h)}"/><text class="tk" x="${L - 12}" y="${gy(h)}">${h}</text>`;
  g += `<line class="ax" x1="${L}" y1="${gy(0)}" x2="${W - R}" y2="${gy(0)}"/><line class="ax" x1="${L}" y1="${gy(0)}" x2="${L}" y2="${gy(top)}"/>`;
  Z.forEach(([a, b, h], r) => {
    const id = n + r, [xa, ha] = pos[a], [xb, hb] = pos[b];
    const t = tone[a] === tone[b] ? tone[a] : 'mix';
    tone[id] = t;
    pos[id] = [(xa + xb) / 2, h];
    g += `<polyline class="cv thin${t === 'mix' ? ' t-b' : t ? ` t-${t}` : ''}" points="${xa},${gy(ha)} ${xa},${gy(h)} ${xb},${gy(h)} ${xb},${gy(hb)}"/>`;
  });
  order.forEach((id, k) => { g += `<text class="${cls('lb', tones[id])}" x="${gx(k)}" y="${gy(0) + 14}" text-anchor="middle">${id}</text>`; });
  g += `<g class="ln"><line x1="${L}" y1="${gy(cut)}" x2="${W - R}" y2="${gy(cut)}"/></g><text class="lb t-hot" x="${W - R - 2}" y="${gy(cut) - 10}" text-anchor="end">cut at ${cut} → 3 groups</text>`;
  g += `<text class="tk" x="${(L + W) / 2}" y="${H - 6}">user (leaf)</text><text class="tk" transform="translate(10 ${(T + H - B) / 2}) rotate(-90)">merge height</text>`;
  return `<figure class="plane">${title ? `<figcaption><b>${title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg>
    <p class="cap">${caption}</p></figure>`;
}

const usersTable = () => table({
  title: 'X: users', sub: '9 rows, no label', cols: ['reading', 'video'], types: ['h / week', 'h / week'],
  rows: USERS, lead: (i) => String(i), wave: true,
});

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '05-clustering',
  code,
  factsTitle: 'The clusters',
  factsFoot: 'Clustering: put close rows in the same group. You choose the distance, the method and k; you decide what each group means.',
  steps: [
  {
    label: 'Distance',
    title: 'Clustering starts with distance',
    kind: 'Concept',
    body: [
      'Nine users of a reading-and-video app. For each we know two numbers: <strong>hours per week reading</strong> and <strong>hours per week watching video</strong>. There is no label column: nobody told us what kinds of users exist. <strong>Clustering</strong> finds groups (<strong>clusters</strong>) of rows that are close to each other and far from the rest.',
      'Everything depends on what “close” means. The usual choice is <strong>Euclidean distance</strong>, the straight-line distance you would measure with a ruler on the chart: subtract the coordinates, square each difference, add them up, take the square root.',
      'Look at the chart before any algorithm: three clumps stand out. Light users (0, 1, 2), heavy users of both (3, 4, 5), and readers (6, 7, 8). This lesson uses these 9 users the whole way through.',
    ],
    example: { title: 'Two distances by hand', steps: [
      'User 0 is (1, 2); user 6 is (8, 2). Differences: 8 − 1 = 7 and 2 − 2 = 0.',
      'Square, add, root: √(7² + 0²) = √49 = <strong>7.0</strong>. Far apart: different groups.',
      'User 0 to user 1 (2, 1): √(1² + 1²) = √2 = <strong>1.41</strong>. Close: same group. Both match the output.',
    ] },
    note: { title: 'In AI', text: 'Texts, images and products are turned into long lists of numbers (embeddings). Clustering them uses exactly this distance, just with hundreds of columns instead of 2.' },
    plain: [
      { term: 'cluster', means: 'A group of rows that are closer to each other than to the other rows.', everyday: 'People at a party standing in little circles.', ai: 'A topic of support tickets, a type of customer, a family of images.' },
      { term: 'Euclidean distance √((x₁−x₂)² + (y₁−y₂)²)', means: 'The straight-line distance between two points: square the differences, add, take the square root (√).', everyday: 'Measuring between two pins on a map with a ruler.', ai: 'The default “how different are these two rows?” in k-means.' },
      { term: 'x² and √', means: 'x² is x times x (7² = 49); √ undoes it (√49 = 7).', everyday: 'A 7 m by 7 m floor is 49 m²; a 49 m² square floor has 7 m sides.', ai: 'Squaring makes every difference positive before adding them up.' },
      { term: 'np.linalg.norm(a − b)', means: 'NumPy’s one call for the length of a − b: the Euclidean distance.', everyday: 'A tape measure instead of doing the sums by hand.', ai: 'Used everywhere to compare feature rows and embeddings.' },
    ],
    lines: linesOf('data'),
    facts: [
      { label: 'Rows', value: '9 users' },
      { label: 'Columns', value: 'reading, video', hint: 'h / week' },
      { label: 'Labels', value: 'none', hot: true },
      { label: 'd(0, 6)', value: '7.0' },
      { label: 'd(0, 1)', value: '1.41' },
    ],
    view: () => row(
      usersTable(),
      usersPlane({ tones: USERS.map(() => 'b' as Tone), title: 'reading h (→) vs video h (↑)', caption: 'Dashed: user 0 → user 6 is 7.0; user 0 → user 1 is 1.41.',
        under: (m) => `<g class="ln t-a"><line x1="${m.X(1)}" y1="${m.Y(2)}" x2="${m.X(8)}" y2="${m.Y(2)}"/></g><g class="ln t-keep"><line x1="${m.X(1)}" y1="${m.Y(2)}" x2="${m.X(2)}" y2="${m.Y(1)}"/></g>` }),
      col(py('data', 'users.py'), output(OUT.data, { title: 'Output', tone: (i) => (i === 1 ? 'a' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Scaling',
    title: 'Scaling: a column in big units takes over the distance',
    kind: 'Step',
    body: [
      'Distance adds up the differences of all columns. If one column is in big units, its differences are big, and it decides almost alone. Store video in <strong>minutes</strong> instead of hours (× 60) and users 0 and 1, who were 1.41 apart, become <strong>60.0</strong> apart, while users 0 and 6 stay 7.0 apart.',
      'k-means then groups users by video time only: the left chart cuts the users into horizontal bands. Light users 0 and 1 land with readers 7 and 6, because their video hours (2, 1) match. Nothing about the users changed, only the unit.',
      'The fix is the one from the Data Preprocessing lesson: <code>StandardScaler</code> puts every column on the same scale (mean 0, spread 1). After it, k-means finds the three real groups again (right chart).',
    ],
    example: { title: 'Users 0 and 1, video in minutes', steps: [
      'User 0: (1 h, 120 min). User 1: (2 h, 60 min).',
      'Distance: √(1² + 60²) = √3601 = <strong>60.0</strong>. The reading difference (1) barely counts.',
      'User 0 to user 6 (8 h, 120 min): √(7² + 0²) = <strong>7.0</strong>. So user 0 now looks closer to a reader than to a light user.',
    ] },
    note: { title: 'Rule', text: 'Scale before k-means, DBSCAN, hierarchical clustering or any distance-based method. Fit the scaler, then cluster the scaled numbers, ideally inside one Pipeline.' },
    plain: [
      { term: 'unit (scale)', means: 'What one step of a column means: 1 hour, 1 minute, 1 dollar.', everyday: 'Your height in millimetres looks like a much bigger number than in metres.', ai: 'Income in dollars (thousands) next to age (tens) would swamp the age.' },
      { term: 'StandardScaler', means: 'Rescales each column to z = (x − mean) / standard deviation, so every column has mean 0 and spread 1.', everyday: 'Grading on the class curve, so every test counts the same.', ai: 'The usual first step before any distance-based model.' },
      { term: 'labels_', means: 'The cluster number k-means gave each row, in row order. The numbers are only names.', everyday: 'Sticky notes “pile 0”, “pile 1”, “pile 2” on each item.', ai: 'Becomes a new “segment” column for later models and reports.' },
    ],
    lines: linesOf('scale'),
    facts: [
      { label: 'd(0, 1) in hours', value: '1.41' },
      { label: 'd(0, 1) in minutes', value: '60.0', hot: true },
      { label: 'Minutes groups', value: 'by video only' },
      { label: 'Scaled groups', value: '0–2 · 3–5 · 6–8' },
    ],
    view: () => row(
      col(
        usersPlane({ unit: 21, tones: ['a', 'a', 'drop', 'keep', 'keep', 'keep', 'a', 'a', 'drop'], title: 'video in minutes',
          caption: 'Bands by video: 0, 1, 6, 7 together.' }),
      ),
      col(
        usersPlane({ unit: 21, tones: GROUP, title: 'after StandardScaler', caption: 'The 3 real groups again.' }),
      ),
      col(py('scale', 'scaling.py'), output(OUT.scale, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Assign',
    title: 'k-means, part 1: give each point to its nearest centre',
    kind: 'Step',
    body: [
      '<strong>k-means</strong> is the most used clustering method. You choose <strong>k</strong>, the number of clusters. It keeps k <strong>centres</strong> (centroids), one point per cluster, and repeats two moves: <em>assign</em> each row to its nearest centre, then <em>move</em> each centre to the middle of its rows.',
      'Here k = 3, and to see the method work we start the centres on users 0, 1 and 3 (a poor start on purpose: two centres sit in the same clump). <code>D</code> holds the distance from every user to every centre: 9 rows × 3 columns. <code>argmin</code> picks, per row, the column with the smallest distance.',
      'Result of the first assign: centre 0 gets users 0 and 2, centre 1 gets users 1, 6, 7, centre 2 gets users 3, 4, 5, 8. Not right yet; the next step fixes it.',
    ],
    example: { title: 'Three rows of D', steps: [
      'User 2 (2, 3): distances 1.41, 2.0, 6.4 → smallest is column 0 → <strong>centre 0</strong>.',
      'User 6 (8, 2): 7.0, 6.08, 6.32 → <strong>centre 1</strong> (the start on user 1 is a little nearer than the one on user 3).',
      'User 8 (9, 3): 8.06, 7.28, 5.83 → <strong>centre 2</strong>.',
    ] },
    note: { title: 'In AI', text: 'This assign step is also how a trained k-means labels new data: km.predict(new_rows) gives each new row its nearest centre.' },
    plain: [
      { term: 'k-means', means: 'A clustering method that keeps k centres and repeats: assign rows to the nearest centre, move centres to the mean of their rows.', everyday: 'Placing 3 ice-cream vans on a beach, then moving each to the middle of its customers.', ai: 'The default first try for segments and for grouping embeddings.' },
      { term: 'k', means: 'How many clusters you ask for. You choose it (step 5 shows how).', everyday: 'Deciding to sort laundry into 3 piles, not 5.', ai: 'The number of segments, topics or groups you want back.' },
      { term: 'centre (centroid)', means: 'One point per cluster that stands for it; in k-means, the mean of its rows.', everyday: 'The middle of a group of friends.', ai: 'A centre can stand in for its group: “the typical ticket”.' },
      { term: 'X[:, None] − C and argmin', means: 'X[:, None] − C subtracts every centre from every row at once (9 × 3 pairs); argmin(axis=1) gives each row the column number of its smallest value.', everyday: 'A mileage table between every town and every depot, then circling the shortest per row.', ai: 'The same one-line trick compares many embeddings with many centres.' },
    ],
    lines: linesOf('assign'),
    facts: [
      { label: 'k', value: '3' },
      { label: 'Start centres', value: 'users 0, 1, 3' },
      { label: 'Centre 0 gets', value: '0, 2' },
      { label: 'Centre 1 gets', value: '1, 6, 7', hot: true },
      { label: 'Centre 2 gets', value: '3, 4, 5, 8' },
    ],
    view: () => {
      const C: Centre[] = [{ at: [1, 2], tone: LIGHT, label: 'c0', side: 'below' }, { at: [2, 1], tone: READ, label: 'c1', side: 'above' }, { at: [6, 8], tone: HEAVY, label: 'c2', side: 'below' }];
      const lab = [0, 1, 0, 2, 2, 2, 1, 1, 2];
      return row(
        usersPlane({ tones: lab.map((k) => C[k].tone), labels: true, centres: C, links: lab.map((k, i) => [i, k] as [number, number]),
          title: 'first assign: nearest start centre', caption: 'Squares: the 3 start centres. Dashed: each user to its nearest.' }),
        col(py('assign', 'assign.py'), output(OUT.assign, { title: 'Output', tone: (i) => (i === 2 || i === 6 || i === 8 ? 'hot' : i === 9 ? 'keep' : '') })),
      );
    },
  },
  {
    label: 'Move + repeat',
    title: 'k-means, part 2: move the centres, repeat until nothing changes',
    kind: 'Step',
    body: [
      'Now each centre moves to the <strong>mean</strong> of the users it got: average their reading hours, average their video hours. The dashed arrows show the three moves. Then assign again with the new centres, move again, and so on.',
      'Round 2 fixes the mistakes: user 1 is now nearer centre 0, and user 8 is nearer centre 1. In round 3 no user changes group, so the centres stop moving: k-means has <strong>converged</strong>. scikit-learn, given the same start, reports <code>n_iter_ = 3</code> and the same final centres.',
      '<code>inertia_</code> is the score k-means tries to make small: the sum of squared distances from every user to its own centre. Here it ends at <strong>8.0</strong>.',
    ],
    example: { title: 'Move, then check', steps: [
      'Centre 0 had users 0 (1, 2) and 2 (2, 3) → mean ((1 + 2) / 2, (2 + 3) / 2) = <strong>(1.5, 2.5)</strong>.',
      'Centre 1 had 1, 6, 7 → ((2 + 8 + 9) / 3, (1 + 2 + 1) / 3) = <strong>(6.33, 1.33)</strong>. Centre 2 had 3, 4, 5, 8 → (7.5, 7).',
      'Round 2: user 1 (2, 1) is 1.58 from centre 0 but 4.35 from centre 1 → switches. User 8 (9, 3): 3.14 from centre 1, 4.27 from centre 2 → switches.',
    ] },
    note: { title: 'In AI', text: 'This loop is cheap: each round is one distance table and one average. That is why k-means runs on millions of embeddings, often with MiniBatchKMeans, which uses a small batch of rows per round.' },
    plain: [
      { term: 'mean', means: 'Add the values, divide by how many: (1 + 2) / 2 = 1.5.', everyday: 'The average mark of a class.', ai: 'A centre is the mean row of its cluster, column by column.' },
      { term: 'converged', means: 'A round changed nothing, so more rounds would change nothing either; the loop stops.', everyday: 'Reshuffling seats until nobody wants to move.', ai: 'n_iter_ tells you how many rounds it took; max_iter caps it.' },
      { term: 'inertia', means: 'The sum, over all rows, of the squared distance to their own centre. Smaller = tighter clusters.', everyday: 'The total walking every customer does to their nearest ice-cream van.', ai: 'Used to compare runs and to choose k (next step).' },
    ],
    lines: linesOf('move'),
    facts: [
      { label: 'After round 1', value: '(1.5, 2.5) · (6.33, 1.33) · (7.5, 7)' },
      { label: 'Rounds', value: '3', hint: 'n_iter_' },
      { label: 'Final centres', value: '(1.67, 2) · (8.67, 2) · (7, 8.33)', hot: true },
      { label: 'Inertia', value: '8.0' },
    ],
    view: () => row(
      usersPlane({ tones: GROUP,
        centres: [{ at: [1.67, 2], tone: LIGHT }, { at: [8.67, 2], tone: READ }, { at: [7, 8.33], tone: HEAVY }],
        moves: [{ from: [1, 2], to: [1.5, 2.5], tone: LIGHT }, { from: [2, 1], to: [6.33, 1.33], tone: READ }, { from: [6, 8], to: [7.5, 7], tone: HEAVY }],
        extra: [{ at: [1.5, 2.5], ghost: true }, { at: [6.33, 1.33], ghost: true }, { at: [7.5, 7], ghost: true }],
        title: 'centres move, then settle', caption: 'Arrows: round 1 moves. Squares: final.' }),
      py('move', 'kmeans.py'),
      output(OUT.move, { title: 'Output', tone: (i) => (i <= 2 ? 'a' : i === 3 ? 'keep' : i === 7 ? 'hot' : '') }),
    ),
  },
  {
    label: 'How many?',
    title: 'Choosing k: the elbow and the silhouette',
    kind: 'Step',
    body: [
      'k-means needs k, but the data has no label telling you how many groups exist. Two checks help. <strong>Inertia</strong> always falls as k grows (with k = 9 every user is its own centre and inertia is 0), so look for the <strong>elbow</strong>: the k after which adding a cluster barely helps. Here: 168.4 → 72.3 → <strong>8.0</strong> → 6.3. The big drops stop at k = 3.',
      'The <strong>silhouette</strong> asks each point: am I much closer to my own cluster than to the next nearest one? It is between −1 and 1; near 1 means clearly in the right group, near 0 means on a border. <code>silhouette_score</code> averages it over all rows. It peaks at <strong>k = 3 (0.759)</strong>.',
      'Both agree here. On real data they often give a range; then pick the k whose groups you can explain and use.',
    ],
    example: { title: 'Silhouette of user 0, k = 3', steps: [
      '<em>a</em> = mean distance to its own cluster (users 1, 2): (1.41 + 1.41) / 2 = <strong>1.41</strong>.',
      '<em>b</em> = mean distance to the nearest other cluster, the readers: (7.0 + 8.06 + 8.06) / 3 = <strong>7.71</strong>.',
      's = (b − a) / max(a, b) = (7.71 − 1.41) / 7.71 = <strong>0.817</strong>, as printed on the last line.',
    ] },
    note: { title: 'Watch out', text: 'Silhouette needs at least 2 clusters; for k = 1 the code just prints 0. And neither score knows your goal: 5 segments a sales team can act on may beat the “best” 3.' },
    plain: [
      { term: 'elbow method', means: 'Plot inertia for k = 1, 2, 3 … and pick the k where the curve bends from steep to flat.', everyday: 'Hiring a 4th cashier cuts the queue a lot, a 9th hardly at all.', ai: 'A quick first guess for the number of segments or topics.' },
      { term: 'silhouette s = (b − a) / max(a, b)', means: 'a: mean distance to my own cluster; b: mean distance to the nearest other cluster; max(a, b) is the bigger of the two.', everyday: 'Am I much nearer my own table at a wedding than the next table?', ai: 'A score for a clustering when there are no labels to check against.' },
      { term: 'silhouette_score / silhouette_samples', means: 'samples gives s for every row; score is their mean.', everyday: 'Each guest’s answer vs the room’s average.', ai: 'Low-s rows are the ambiguous ones worth a human look.' },
    ],
    lines: linesOf('k'),
    facts: [
      { label: 'Inertia k = 2, 3, 4', value: '72.3 · 8.0 · 6.3' },
      { label: 'Elbow', value: 'k = 3' },
      { label: 'Best silhouette', value: '0.759 at k = 3', hot: true },
      { label: 's of user 0', value: '0.817' },
    ],
    view: () => {
      const IN: XY[] = [[1, 168.44], [2, 72.33], [3, 8.0], [4, 6.33], [5, 4.67], [6, 3.0]];
      const SI: XY[] = [[2, 0.526], [3, 0.759], [4, 0.532], [5, 0.31], [6, 0.098]];
      return row(
        col(
          plane({ x: [0, 7], y: [0, 200], unit: 30, unitY: 0.7, step: 1, stepY: 40, padL: 30, title: 'inertia by k (elbow)',
            paths: [{ pts: IN }],
            points: IN.map(([k, v]) => ({ at: [k, v] as XY, tone: (k === 3 ? 'keep' : '') as Tone, label: k <= 3 ? String(v) : undefined, side: 'right' as const, lift: k === 3 ? 10 : 0 })) }),
          plane({ x: [0, 7], y: [0, 1], unit: 30, unitY: 120, step: 1, stepY: 0.25, padL: 30, title: 'silhouette by k',
            paths: [{ pts: SI, tone: 'a' }],
            points: SI.map(([k, v]) => ({ at: [k, v] as XY, tone: (k === 3 ? 'keep' : 'a') as Tone, label: k === 3 ? String(v) : undefined, side: 'above' as const })) }),
        ),
        py('k', 'choose_k.py'),
        output(OUT.k, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 6 ? 'hot' : '') }),
      );
    },
  },
  {
    label: 'Start points',
    title: 'Bad starts, k-means++ and n_init',
    kind: 'Concept',
    body: [
      'k-means only ever moves downhill: each round lowers the inertia, then it stops. From a bad start it can stop in a poor answer, a <strong>local minimum</strong>. With purely random starts (<code>init=\'random\'</code>) and seed 0, it merges light users and readers into one cluster and splits the heavy users in two: inertia <strong>79.83</strong> instead of 8.0.',
      'Two fixes, used together. <strong>k-means++</strong> spreads the starts out: the first centre is a random row, and each next one is picked with a chance that grows with its squared distance from the centres already chosen, so far-away clumps get a centre. <strong><code>n_init=10</code></strong> runs the whole thing 10 times from different starts and keeps the run with the lowest inertia.',
      '<code>random_state</code> fixes the random choices, so you get the same result every run.',
    ],
    example: { title: 'Seed 0 vs seed 1 vs k-means++', steps: [
      'Random start, seed 0: labels [1 1 1 0 0 2 1 1 1] → users 0–2 and 6–8 share label 1. Inertia 79.83.',
      'Random start, seed 1: the 3 real groups, inertia 8.0. Same data, different luck.',
      'k-means++ with n_init=10: the 3 real groups, inertia 8.0, every time.',
    ] },
    note: { title: 'Tip', text: 'Always pass n_init yourself (this lesson uses 10). Comparing inertia only makes sense between runs with the same k and the same data.' },
    plain: [
      { term: 'local minimum', means: 'An answer that no small change improves, but that is not the best overall.', everyday: 'A hiker in fog who stops in a small dip, not the deepest valley.', ai: 'Many training methods, neural networks too, can get stuck like this.' },
      { term: 'k-means++', means: 'A way to choose start centres far apart from each other, picked at random but weighted by squared distance.', everyday: 'Spreading the first ice-cream vans along the beach instead of parking them together.', ai: 'scikit-learn’s default init for KMeans.' },
      { term: 'n_init', means: 'How many full runs from different starts; the one with the lowest inertia is kept.', everyday: 'Taking 10 photos and keeping the sharpest.', ai: 'Costs n_init times the time; 10 is a common choice.' },
      { term: 'random_state (seed)', means: 'A number that fixes the random choices, so a run can be repeated exactly.', everyday: 'Shuffling a deck the same way every time.', ai: 'Makes experiments repeatable and results comparable.' },
    ],
    lines: linesOf('init'),
    facts: [
      { label: 'Random, seed 0', value: '79.83', hint: 'stuck' },
      { label: 'Random, seed 1', value: '8.0' },
      { label: 'k-means++, n_init=10', value: '8.0', hot: true },
    ],
    view: () => col(
      row(
        usersPlane({ unit: 20, tones: [READ, READ, READ, LIGHT, LIGHT, HEAVY, READ, READ, READ], title: 'random, seed 0: inertia 79.83',
          centres: [{ at: [6.5, 8.5], tone: LIGHT }, { at: [5.17, 2], tone: READ }, { at: [8, 8], tone: HEAVY }] }),
        usersPlane({ unit: 20, tones: GROUP, title: 'k-means++, n_init=10: inertia 8.0',
          centres: [{ at: [1.67, 2], tone: LIGHT }, { at: [8.67, 2], tone: READ }, { at: [7, 8.33], tone: HEAVY }] }),
      ),
      row(py('init', 'starts.py'), output(OUT.init, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Where it fails',
    title: 'Where k-means fails: curved shapes, uneven sizes',
    kind: 'Concept',
    body: [
      'k-means gives every point to its <strong>nearest centre</strong>. So the border between two clusters is always a straight line halfway between their centres, and each cluster is a round-ish blob. When real groups are not like that, k-means gets them wrong, however long it runs.',
      '<strong>Curved shapes.</strong> <code>make_moons</code> makes two interlocking half-circles. k-means cuts straight across them (top). <strong>Uneven sizes.</strong> A big wide group of 150 next to a small tight one of 30: the halfway line sits too close to the big group, so k-means hands 15 of its points to the small one (sizes 135 / 45).',
      'To measure this we compare with the true groups using the <strong>adjusted Rand index (ARI)</strong>: 1 means the same grouping, 0 means no better than random. Moons: 0.26. Uneven: 0.66. The next steps show methods that handle both.',
    ],
    example: { title: 'Read the output', steps: [
      'Moons: ARI 0.26 → most points are in a cluster with half of the wrong moon.',
      'Uneven: k-means sizes <code>[135 45]</code>, true sizes 150 and 30 → 15 points moved.',
      'ARI 0.66: better than random, still clearly wrong.',
    ] },
    note: { title: 'In AI', text: 'Always plot or inspect a sample of each cluster. A clean-looking k-means result can still cut a real group in half.' },
    plain: [
      { term: 'make_moons / make_blobs', means: 'scikit-learn functions that make fake 2D test data: two half-moons, or round blobs of chosen sizes and spreads.', everyday: 'A practice dummy for testing a method before real data.', ai: 'Toy data shows a method’s weak spots in seconds.' },
      { term: 'adjusted Rand index (ARI)', means: 'Compares two groupings: 1 = identical, 0 = as good as random. The group numbers themselves do not matter.', everyday: 'Checking two people’s sorting of the same socks, whatever they named the piles.', ai: 'Scores a clustering when some true groups are known.' },
      { term: 'cluster_std', means: 'How spread out each blob is (its standard deviation).', everyday: 'A tight crowd at the stage vs people scattered over a field.', ai: 'Real segments have very different spreads, which hurts k-means.' },
    ],
    lines: linesOf('fail'),
    facts: [
      { label: 'Moons ARI', value: '0.26', hot: true },
      { label: 'Uneven: true sizes', value: '150 / 30' },
      { label: 'Uneven: k-means', value: '135 / 45' },
      { label: 'Uneven ARI', value: '0.66' },
    ],
    view: () => row(
      col(
        cloud(MOON_SPEC('moons: k-means, k = 2', 'A straight cut through both moons.'), MOONS.map(([x, y, k]) => [x, y, two('a', '')(k)])),
        cloud(BLOB_SPEC('uneven: k-means, k = 2', 'Teal took 15 points of the big group.'), BLOBS.map(([x, y, , k]) => [x, y, two('a', 'keep')(k)])),
      ),
      py('fail', 'fails.py'),
      output(OUT.fail, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : '') }),
    ),
  },
  {
    label: 'DBSCAN',
    title: 'DBSCAN: clusters are dense regions, the rest is noise',
    kind: 'Step',
    body: [
      '<strong>DBSCAN</strong> has no centres and no k. It asks: where are points packed closely? Two settings: <code>eps</code>, a radius, and <code>min_samples</code>, how many points (counting itself) must lie within eps. A point that has that many is a <strong>core point</strong>. Core points within eps of each other join one cluster; points near a core point but not core themselves are <strong>border points</strong>; everything else is <strong>noise</strong>, label <code>-1</code>.',
      'We add one odd user (4, 6), number 9, between the groups. With eps = 1.5 and min_samples = 3, users 0, 4 and 6 are core points (circles), the others join as border points, and user 9 is noise. k-means would have forced it into some group.',
      'Because clusters grow from point to point, they can take any shape: on the moons DBSCAN finds both half-circles exactly (ARI 1.0).',
    ],
    example: { title: 'Check three users, eps 1.5', steps: [
      'User 0 (1, 2): users 1 and 2 are both 1.41 away → 3 points with itself → <strong>core</strong>.',
      'User 1 (2, 1): only user 0 within 1.5 (user 2 is 2.0 away) → 2 points → not core, but next to core 0 → <strong>border</strong>.',
      'User 9 (4, 6): the nearest user is 3 at 2.83 → nothing within 1.5 → <strong>noise (−1)</strong>.',
    ] },
    note: { title: 'In AI', text: 'The noise label is useful in itself: odd transactions, broken records or off-topic documents fall out as −1 instead of polluting a cluster.' },
    plain: [
      { term: 'DBSCAN', means: 'Density-Based Spatial Clustering of Applications with Noise: clusters are areas where points are packed close together.', everyday: 'Spotting crowds on a beach from above: dense patches are groups, lone walkers are not.', ai: 'Finds groups of any shape and flags outliers, with no k to choose.' },
      { term: 'eps and min_samples', means: 'eps: the radius to look around a point. min_samples: how many points (itself included) must be inside it.', everyday: '“A crowd is at least 3 people within 1.5 m of each other.”', ai: 'Scaled data matters again: eps is a distance.' },
      { term: 'core / border / noise', means: 'Core: has min_samples within eps. Border: within eps of a core point. Noise: neither, label −1.', everyday: 'Core: inside the crowd. Border: at its edge. Noise: walking alone.', ai: 'core_sample_indices_ lists the core rows.' },
    ],
    lines: linesOf('dbscan'),
    facts: [
      { label: 'eps / min_samples', value: '1.5 / 3' },
      { label: 'Core points', value: '0, 4, 6' },
      { label: 'Noise', value: 'user 9', hint: 'label −1', hot: true },
      { label: 'Moons ARI', value: '1.0' },
    ],
    view: () => row(
      usersPlane({ unit: 22, tones: GROUP, title: 'eps = 1.5, min_samples = 3',
        extra: [{ at: [4, 6], tone: 'drop', label: '9 noise', side: 'right' }],
        under: (m) => ([[1, 2, LIGHT], [7, 9, HEAVY], [8, 2, READ]] as [number, number, Tone][]).map(([x, y, tn]) =>
          `<circle class="${cls('pg', tn)}" cx="${m.X(x)}" cy="${m.Y(y)}" r="${1.5 * m.u}" style="stroke-dasharray:4 3"/>`).join(''),
        caption: 'Circles: eps around the 3 core points (0, 4, 6).' }),
      cloud({ ...MOON_SPEC('moons: DBSCAN', 'Both moons found, no k given.'), unit: 44 }, MOONS.map(([x, y, , d]) => [x, y, two('a', '')(d)])),
      col(py('dbscan', 'dbscan.py'),
        output(OUT.dbscan, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Hierarchical',
    title: 'Hierarchical clustering: merge the closest, draw the tree',
    kind: 'Step',
    body: [
      '<strong>Agglomerative</strong> (bottom-up) clustering starts with every user as its own cluster. Then it repeats one move: <strong>merge the two closest clusters</strong>. After 8 merges, all 9 users are one cluster. The distance between two clusters needs a rule, the <strong>linkage</strong>: with <code>average</code> it is the average distance over all pairs of their members.',
      'SciPy’s <code>linkage</code> returns one row per merge: <code>[a, b, height, size]</code>. a and b are the merged clusters (0–8 are users; 9, 10, … are clusters made by earlier rows, in order), height is their distance, size is how many users the new cluster holds.',
      'The <strong>dendrogram</strong> draws those merges as a tree; the height of each bridge is the merge distance. Cut the tree with a flat line and every branch below it is a cluster. Merges stay low (≤ 1.71) and then jump to 6.62: cutting in that gap gives 3 groups, the same ones <code>AgglomerativeClustering(n_clusters=3)</code> returns.',
    ],
    example: { title: 'Row 4 of Z: [2, 9, 1.71, 3]', steps: [
      'Row 1 merged users 0 and 1 → that new cluster is number 9.',
      'User 2 to cluster 9: to user 0 it is 1.41, to user 1 it is 2.0 → average (1.41 + 2.0) / 2 = <strong>1.71</strong>.',
      'So row 4 merges user 2 with cluster 9 at height 1.71; the new cluster (number 12) has 3 users.',
    ] },
    note: { title: 'In AI', text: 'A tree lets you choose the number of groups after the fact: cut high for a few broad topics, low for many narrow ones, from one run.' },
    plain: [
      { term: 'agglomerative clustering', means: 'Start with one cluster per row; keep merging the two closest clusters.', everyday: 'Building a family tree from the closest relatives upwards.', ai: 'Builds topic trees from document embeddings.' },
      { term: 'linkage (average)', means: 'The rule for the distance between two clusters; average = mean distance over all pairs of members. Others: single (closest pair), complete (farthest pair), ward (smallest rise in inertia).', everyday: 'How far apart two towns are: centre to centre, nearest houses, or farthest houses.', ai: 'The choice changes the shape of the clusters you get.' },
      { term: 'dendrogram', means: 'A tree diagram of the merges; the height of each join is the distance at which it happened.', everyday: 'A tournament bracket drawn upside down.', ai: 'Shows how many groups the data supports: look for a big gap in heights.' },
    ],
    lines: linesOf('tree'),
    facts: [
      { label: 'Merges', value: '8', hint: '9 users → 1' },
      { label: 'Low merges', value: '1.41, 1.71' },
      { label: 'Jump', value: '1.71 → 6.62', hot: true },
      { label: 'Cut', value: '3 clusters' },
    ],
    view: () => row(
      dendrogram([[0, 1, 1.41, 2], [6, 7, 1.41, 2], [4, 5, 1.41, 2], [2, 9, 1.71, 3], [8, 10, 1.71, 3], [3, 11, 1.71, 3], [13, 14, 6.62, 6], [12, 15, 7.71, 9]],
        9, GROUP, 4, 'dendrogram (average linkage)', 'Grey bridges join different groups; they sit far above the rest.'),
      col(py('tree', 'tree.py'), output(OUT.tree, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 6 || i === 7 ? 'drop' : i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Soft groups',
    title: 'Gaussian mixtures: soft groups with their own size and spread',
    kind: 'Step',
    body: [
      'A <strong>Gaussian mixture model</strong> (GMM) says: the data is a mix of a few bell-shaped clouds. Each cloud has its own centre, its own spread and its own <strong>weight</strong> (share of the points). Fitting finds those numbers. Because every cloud has its own spread, the wide group can claim its far-out points.',
      'On the uneven data from step 7 it gets the sizes exactly right: 150 and 30, with weights 0.84 and 0.16. Even better, it gives <strong>soft</strong> answers: <code>predict_proba</code> returns, for each point, the probability of each cloud. k-means only gives a hard label.',
      'The three test points sit between the groups. k-means puts all three in the small group (label 1). The GMM says (1.5, 0) is 100% the big group, (2.5, 0) is 84% big, and only (3, 0) is 99% small.',
    ],
    example: { title: 'Read predict_proba', steps: [
      'Row [1. 0.] for (1.5, 0): probability 1.00 big cloud, 0.00 small.',
      'Row [0.84 0.16] for (2.5, 0): probably big, but not sure. A hard label hides this.',
      'Row [0.01 0.99] for (3, 0): small. Each row adds up to 1.',
    ] },
    note: { title: 'In AI', text: 'Soft membership is useful when items belong to several groups: a document 70% “billing” and 30% “shipping”, or a user who is partly a reader, partly a watcher.' },
    plain: [
      { term: 'Gaussian (bell curve)', means: 'The normal distribution: most values near the centre, fewer and fewer further out.', everyday: 'Heights of adults: many near average, few very short or very tall.', ai: 'GMMs model each cluster as one such bell, in any number of columns.' },
      { term: 'mixture and weights_', means: 'The data is a blend of several bells; weights_ are their shares (they add up to 1).', everyday: 'A bag of 84% small apples and 16% big ones.', ai: 'weights_ tell you how big each segment is.' },
      { term: 'soft vs hard assignment', means: 'Hard: one label per point. Soft: a probability for every cluster.', everyday: '“You are 84% likely in group A” vs “you are in group A”.', ai: 'Soft scores flag the unsure rows for review.' },
    ],
    lines: linesOf('gmm'),
    facts: [
      { label: 'GMM sizes', value: '150 / 30', hot: true },
      { label: 'Weights', value: '0.84 / 0.16' },
      { label: '(2.5, 0)', value: '84% big', hint: 'k-means: small' },
    ],
    view: () => {
      const NEW: XY[] = [[1.5, 0], [2.5, 0], [3, 0]];
      const s = BLOB_SPEC('uneven data: Gaussian mixture', 'Amber: big cloud. Teal: small. Squares A, B, C: new points.');
      const m = mapper(s);
      const sq = NEW.map(([x, y], i) => `<rect class="pp" x="${m.X(x) - 6}" y="${m.Y(y) - 6}" width="12" height="12" rx="2" style="stroke:var(--ink);stroke-width:2"/><text class="lb" x="${m.X(x)}" y="${m.Y(y) - 16 - (i % 2) * 14}" text-anchor="middle">${'ABC'[i]}</text>`).join('');
      const P = [1.0, 0.84, 0.01];
      return row(
        col(cloud(s, BLOBS.map(([x, y, , , g]) => [x, y, two('a', 'keep')(g)]), sq),
        table({ title: 'new points', cols: ['point', 'k-means'], rows: NEW.map(([x, y], i) => [`${'ABC'[i]} (${x}, ${y})`, 'small']),
          check: { head: 'GMM P(big)', cell: (i) => bar(P[i] * 0.7, P[i].toFixed(2), 'a') } })),
        col(py('gmm', 'gmm.py'), output(OUT.gmm, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : i === 5 ? 'drop' : '') })),
      );
    },
  },
  {
    label: 'In AI',
    title: 'Clustering in AI work: topics, duplicates, a diverse sample',
    kind: 'Why it matters',
    body: [
      'The same tools work on text once each text is a row of numbers. Here 10 support tickets become <strong>TF-IDF</strong> vectors (from the Data Preprocessing lesson: one column per word, weighted by how rare the word is). k-means with k = 3 finds the three topics: refunds, passwords, parcels.',
      '<strong>Near-duplicates</strong>: <strong>cosine similarity</strong> compares the direction of two vectors, 1 = same words in the same proportions. Tickets 1 and 2 differ only in capitals and “?!”, so they score <strong>1.0</strong>: drop one before training or labelling. Tickets 7 and 8 share a topic but are different questions: 0.61.',
      '<strong>A diverse sample</strong>: the ticket nearest each centre (<code>km.transform</code> gives distances to all centres) is a good representative. Picking one per cluster gives a small set that covers every topic, handy for labelling or for checking a model by hand.',
    ],
    example: { title: 'Where each line comes from', steps: [
      'Labels <code>[2 2 2 2 0 0 0 1 1 1]</code>: rows 0–3 refunds, 4–6 passwords, 7–9 parcels.',
      'S[1, 2] = 1.0 → duplicate. S[7, 8] = 0.61 → same topic, different text.',
      'Nearest to each centre: 4 “reset my password”, 7 “where is my parcel”, 1 “how do I get a refund”.',
    ] },
    note: { title: 'In real projects', text: 'Use embeddings from an embedding model instead of TF-IDF, so “money back” lands near “refund”. Embedding models are not installed here; after the vectors, the clustering code is the same. Other uses: customer segments, grouping search queries, and keeping one example per cluster to de-duplicate training data.' },
    plain: [
      { term: 'TF-IDF', means: 'Turns each text into one number per word: how often it appears here, down-weighted if it appears in many texts.', everyday: 'Highlighting the words that make this letter different from the others.', ai: 'A fast baseline before embeddings.' },
      { term: 'cosine similarity', means: 'How closely two vectors point the same way: 1 = same direction, 0 = nothing in common.', everyday: 'Two recipes with the same ingredients in the same proportions.', ai: 'The standard score for comparing embeddings and finding duplicates.' },
      { term: 'near-duplicate', means: 'Two items that are almost the same, such as a copy with different capitals or punctuation.', everyday: 'The same photo saved twice under different names.', ai: 'Removing them stops a model from over-learning repeated examples.' },
      { term: 'km.transform', means: 'Returns each row’s distance to every centre (rows × k); argmin(axis=0) finds the closest row for each centre.', everyday: 'For each ice-cream van, the customer standing closest.', ai: 'Picks one representative per cluster for a diverse sample.' },
    ],
    lines: [...linesOf('docs'), ...linesOf('ai')],
    facts: [
      { label: 'Tickets', value: '10' },
      { label: 'Topics', value: '3', hint: 'k = 3' },
      { label: 'Duplicate pair', value: '1 & 2: 1.0', hot: true },
      { label: 'Representatives', value: '4, 7, 1' },
    ],
    view: () => {
      const DOCS = src('docs').match(/"[^"]*"/g)!.map((d) => d.slice(1, -1));
      const LAB = [2, 2, 2, 2, 0, 0, 0, 1, 1, 1];
      const tn = (k: number): Tone => (k === 2 ? 'a' : k === 0 ? 'b' : 'keep');
      return row(
        table({ title: 'docs', sub: '10 tickets', cols: ['ticket', 'label'], rows: DOCS.map((d, i) => [d, LAB[i]]), lead: (i) => String(i),
          rowTone: (i) => tn(LAB[i]), gapAfter: [3, 6],
          check: { head: 'note', cell: (i) => (i === 2 ? 'dup of 1' : [4, 7, 1].includes(i) ? 'nearest centre' : ''), tone: (i) => (i === 2 ? 'hot' : '') } }),
        col(py('ai', 'tickets.py'), output(OUT.ai, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i >= 2 ? 'keep' : '') })),
      );
    },
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about clustering',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'The most asked are 2 (walk me through k-means), 4 (how do you choose k) and 7 (when does it fail). Be ready to draw the assign → move loop on a whiteboard with a few points.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Never say inertia picks k on its own: it always falls as k grows, to 0 at one row per cluster. And never treat cluster 0 as meaning something fixed; after a rerun it can be another group.' },
    view: () => row(col(...CL_QA.slice(0, 5)), col(...CL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); they run on their own.',
      'In exercise 3 the elbow and the silhouette agree on k = 3: inertia falls from 3,088 to 367, then only to 321, and the silhouette peaks at 0.832. On real data they often disagree, and then you look at the groups and decide.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand or write the code yourself.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing (the points, eps, the linkage) and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rerun exercise 3 with cluster_std=2.5 so the blobs overlap. Does the elbow still show? Then fit a GaussianMixture with 3 components and look at predict_proba for the points between blobs.' },
    lines: linesOf('practice'),
    view: () => row(
      col(...CL_PRACTICE),
      col(py('practice', 'practice.py'), output(OUT.practice, { title: 'Answers', tone: (i) => (i === 3 ? 'keep' : i === 7 ? 'keep' : i === 10 ? 'keep' : i === 9 ? 'drop' : '') })),
    ),
  },
  ],
};
