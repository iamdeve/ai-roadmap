// 01 · Discrete Mathematics: sets, logic, XOR, combinations, graphs and their
// matrices, breadth-first and depth-first search, the cheapest path
// (Dijkstra), directed graphs, trees, counting and growth, then ten interview
// questions and five practice exercises.
//
// Drawn as flat 2D diagrams: sets as a Venn diagram, logic as truth tables,
// graphs as real nodes and edges, growth on a coordinate plane. Every output
// below was printed by Python 3.11 with NumPy 1.25 and scikit-learn 1.3
// (run, not typed); the DFS / Dijkstra step and the practice ran with
// Python 3.13.
//
// Added in December 2026 after a math gap check: modular arithmetic, hashing,
// the pigeonhole and birthday problems and proof by induction; 2 interview
// questions and practice 6 to 8, run with Python 3.13.

import type { Lesson } from '../types';
import { code as codeBox, col, fn, graph, output, plane, row, table, venn } from '../views';
import type { GraphEdge, GraphNode, Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SETS = `A = {"the", "cat", "sat", "mat"}
B = {"the", "dog", "sat", "log"}
print(sorted(A & B))     # in both
print(sorted(A | B))     # in either
print(sorted(A - B))     # only in A
print(round(len(A & B) / len(A | B), 2))`;
const OUT_SETS = `['sat', 'the']
['cat', 'dog', 'log', 'mat', 'sat', 'the']
['cat', 'mat']
0.33`;

const PY_LOGIC = `for a in (0, 1):
    for b in (0, 1):
        print(a, b, "|", a and b, a or b, int(not a))`;
const OUT_LOGIC = `0 0 | 0 0 1
0 1 | 0 1 1
1 0 | 0 1 0
1 1 | 1 1 0`;

const PY_XOR = `for a in (0, 1):
    for b in (0, 1):
        h1 = int(a + b > 0.5)    # line 1: OR
        h2 = int(a + b < 1.5)    # line 2: not both
        print(a, b, "|", a ^ b, "|", h1, h2, h1 & h2)`;
const OUT_XOR = `0 0 | 0 | 0 1 0
0 1 | 1 | 1 1 1
1 0 | 1 | 1 1 1
1 1 | 0 | 1 0 0`;

const PY_COMB = `from itertools import combinations, permutations
from math import comb, factorial
tokens = ["The", "cat", "sat", "on", "mat"]
pairs = list(combinations(tokens, 2))
print(len(pairs), pairs[:3])
print(comb(5, 2), comb(1000, 2))
print(factorial(5), len(list(permutations(tokens))))`;
const OUT_COMB = `10 [('The', 'cat'), ('The', 'sat'), ('The', 'on')]
10 499500
120 120`;

const PY_GRAPH = `G = {"A": ["B", "C"], "B": ["A", "D", "E"], "C": ["A", "D"],
     "D": ["B", "C", "E"], "E": ["B", "D", "F"], "F": ["E"]}
print(len(G))                                 # nodes
print(sum(len(v) for v in G.values()) // 2)   # edges
print({n: len(G[n]) for n in G})              # degree`;
const OUT_GRAPH = `6
7
{'A': 2, 'B': 3, 'C': 2, 'D': 3, 'E': 3, 'F': 1}`;

const PY_ADJ = `names = list(G)
Adj = np.array([[int(m in G[n]) for m in names]
                for n in names])
print(Adj)
print(Adj.sum(), (Adj == Adj.T).all())
print(Adj[1])            # row B`;
const OUT_ADJ = `[[0 1 1 0 0 0]
 [1 0 0 1 1 0]
 [1 0 0 1 0 0]
 [0 1 1 0 1 0]
 [0 1 0 1 0 1]
 [0 0 0 0 1 0]]
14 True
[1 0 0 1 1 0]`;

const PY_BFS = `from collections import deque
def bfs(start):
    dist, todo = {start: 0}, deque([start])
    while todo:
        n = todo.popleft()
        for m in G[n]:
            if m not in dist:
                dist[m] = dist[n] + 1
                todo.append(m)
        print(n, "→ queue", list(todo))
    return dist
print(bfs("A"))`;
const OUT_BFS = `A → queue ['B', 'C']
B → queue ['C', 'D', 'E']
C → queue ['D', 'E']
D → queue ['E']
E → queue ['F']
F → queue []
{'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 3}`;

const PY_DFS = `def dfs(n, seen=None):                 # go deep first, then back up
    seen = seen if seen is not None else []
    seen.append(n)
    for m in G[n]:
        if m not in seen:
            dfs(m, seen)
    return seen
print(dfs("A"))

import heapq
W = {("A", "B"): 4, ("A", "C"): 1, ("B", "D"): 1, ("C", "D"): 2,
     ("B", "E"): 5, ("D", "E"): 1, ("E", "F"): 2}
cost = lambda p, q: W.get((p, q)) or W[(q, p)]

def dijkstra(start):                   # always grow the cheapest node next
    best, prev, heap = {start: 0}, {}, [(0, start)]
    while heap:
        d, n = heapq.heappop(heap)
        if d > best[n]:
            continue
        for m in G[n]:
            nd = d + cost(n, m)
            if nd < best.get(m, float("inf")):
                best[m], prev[m] = nd, n
                heapq.heappush(heap, (nd, m))
    return best, prev
best, prev = dijkstra("A")
print(best)
path, n = ["F"], "F"
while n != "A":
    n = prev[n]; path.append(n)
print(path[::-1], best["F"])
print("BFS path A-B-E-F costs", cost("A", "B") + cost("B", "E") + cost("E", "F"))`;
const OUT_DFS = `['A', 'B', 'D', 'C', 'E', 'F']
{'A': 0, 'B': 4, 'C': 1, 'D': 3, 'E': 4, 'F': 6}
['A', 'C', 'D', 'E', 'F'] 6
BFS path A-B-E-F costs 11`;

const PY_PRACTICE = `from itertools import combinations
from math import comb, factorial, ceil, log2
from graphlib import TopologicalSorter, CycleError

# P1. sets: how alike are two sentences? (Jaccard = shared / all)
a = set("the cat sat on the mat".split())
b = set("the dog sat on the log".split())
print("P1 shared", sorted(a & b), "all", len(a | b), "Jaccard", round(len(a & b) / len(a | b), 2))

# P2. counting: pairs among 8 tokens, orders of 8, teams of 3 from 10
print("P2 pairs", comb(8, 2), "orders", factorial(8), "teams", comb(10, 3), len(list(combinations(range(10), 3))))

# P3. logic: when is (rain AND NOT umbrella) true?
for rain in (0, 1):
    for umbrella in (0, 1):
        print("P3 rain", rain, "umbrella", umbrella, "-> wet", int(rain and not umbrella))

# P4. a pipeline with a loop cannot be ordered
steps = {"train": {"clean"}, "clean": {"load"}, "evaluate": {"train"}}
print("P4 order", list(TopologicalSorter(steps).static_order()))
steps["load"] = {"evaluate"}                # now load waits for evaluate: a cycle
try:
    list(TopologicalSorter(steps).static_order())
except CycleError:
    print("P4 cycle found: no valid order")

# P5. growth: worst-case steps to find one item among n
for n in [1_000, 1_000_000, 1_000_000_000]:
    print("P5 n", n, "linear search", n, "binary search", ceil(log2(n)))

# P6. the smallest group where two people more likely than not share a birthday
p, n = 1.0, 0
while 1 - p <= 0.5:
    p *= (365 - n) / 365; n += 1
print("P6", n)

# P7. 7^100 mod 13, without computing 7^100
print("P7", pow(7, 100, 13))

# P8. buckets needed so 1,000 keys fill a hash table to at most 75 percent
print("P8", ceil(1000 / 0.75))`;
const OUT_PRACTICE = `P1 shared ['on', 'sat', 'the'] all 7 Jaccard 0.43
P2 pairs 28 orders 40320 teams 120 120
P3 rain 0 umbrella 0 -> wet 0
P3 rain 0 umbrella 1 -> wet 0
P3 rain 1 umbrella 0 -> wet 1
P3 rain 1 umbrella 1 -> wet 0
P4 order ['load', 'clean', 'train', 'evaluate']
P4 cycle found: no valid order
P5 n 1000 linear search 1000 binary search 10
P5 n 1000000 linear search 1000000 binary search 20
P5 n 1000000000 linear search 1000000000 binary search 30
P6 23
P7 9
P8 1334`;

const PY_DAG = `from graphlib import TopologicalSorter
dag = {"mul": ["x", "W"], "add": ["mul", "b"],
       "relu": ["add"], "loss": ["relu", "t"]}
print(list(TopologicalSorter(dag).static_order()))
x, W, b, t = 2.0, 0.5, 1.0, 3.0
mul = W * x                # forward, front to back
add = mul + b
y = max(add, 0)            # ReLU
loss = (y - t) ** 2
print(mul, add, y, loss)
d_y = 2 * (y - t)          # backward, back to front
d_add = d_y * (1 if add > 0 else 0)
print(d_y, d_add, d_add, d_add * x)   # d_b, d_W`;
const OUT_DAG = `['x', 'W', 'b', 't', 'mul', 'add', 'relu', 'loss']
1.0 2.0 2.0 1.0
-2.0 -2.0 -2.0 -4.0`;

const PY_TREE = `from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_text
X = [[1, 1], [1, 1], [1, 0], [1, 0],  # rain, windy
     [0, 1], [0, 0], [0, 1], [0, 0]]
y = ["raincoat", "raincoat", "umbrella", "umbrella",
     "t-shirt", "t-shirt", "t-shirt", "t-shirt"]
tree = DecisionTreeClassifier(random_state=0)
tree.fit(X, y)
print(export_text(tree, feature_names=["rain", "windy"]))
print(tree.get_depth(), tree.get_n_leaves())
print(tree.predict([[1, 0], [0, 1]]))`;
const OUT_TREE = `|--- rain <= 0.50
|   |--- class: t-shirt
|--- rain >  0.50
|   |--- windy <= 0.50
|   |   |--- class: umbrella
|   |--- windy >  0.50
|   |   |--- class: raincoat

2 3
['umbrella' 't-shirt']`;

const PY_COUNT = `from itertools import product
print(["".join(c) for c in product("01", repeat=3)])
print([2 ** n for n in range(1, 11)])
print(2 ** 20, 2 ** 40)
print(f"{50_000 ** 10:.2e}")    # 10-word sentences`;
const OUT_COUNT = `['000', '001', '010', '011', '100', '101', '110', '111']
[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
1048576 1099511627776
9.77e+46`;

const PY_GROWTH = `import math
for n in (10, 20, 30, 40):
    log_n = math.log2(n)
    print(n, round(log_n, 1), round(n * log_n), n ** 2, 2 ** n)`;
const OUT_GROWTH = `10 3.3 33 100 1024
20 4.3 86 400 1048576
30 4.9 147 900 1073741824
40 5.3 213 1600 1099511627776`;

// added in December 2026 after a gap check (Python 3.13, NumPy 2.5.5, SciPy 1.18.1, SymPy)
const PY_HASH = `import hashlib, math
print(17 % 5, (-3) % 5, (7 * 8) % 10, pow(3, 200, 7))      # remainders; pow with a modulus stays small
def bucket(key, n=8):                                    # a hash table puts key k in bucket hash(k) mod n
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n
keys = ['ali', 'sara', 'omar', 'hina', 'bilal', 'zara', 'usman', 'ayesha', 'kamran', 'nida']
b = [bucket(k) for k in keys]
print(b, 'collisions:', len(keys) - len(set(b)))          # 10 keys, 8 buckets: pigeonhole says at least 2 share
def p_shared(n, days=365):                               # birthday problem: chance some 2 of n share
    return 1 - math.prod((days - i) / days for i in range(n))
print('23 people %.3f, 50 people %.3f' % (p_shared(23), p_shared(50)))
approx = lambda n, N: 1 - math.exp(-n * n / (2 * N))     # the same chance for big numbers
print('100,000 ids in 2^32 slots: %.2f; in 2^64 slots: %.1e' % (approx(1e5, 2 ** 32), approx(1e5, 2 ** 64)))
for n in (1, 5, 10, 100):                                # induction claim: 1 + 2 + ... + n = n(n + 1) / 2
    assert sum(range(1, n + 1)) == n * (n + 1) // 2
print('base n = 1: 1 = 1; step: n(n+1)/2 + (n+1) = (n+1)(n+2)/2; checked for 1, 5, 10, 100')`;
const OUT_HASH = `2 2 6 2
[6, 5, 3, 1, 1, 5, 7, 0, 3, 7] collisions: 4
23 people 0.507, 50 people 0.970
100,000 ids in 2^32 slots: 0.69; in 2^64 slots: 2.7e-10
base n = 1: 1 = 1; step: n(n+1)/2 + (n+1) = (n+1)(n+2)/2; checked for 1, 5, 10, 100`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one file; each step lights up its own block.
const parts: [string, string][] = [
  ['# sets: which words do two documents share?', PY_SETS],
  ['# logic: AND, OR, NOT on 0 and 1', PY_LOGIC],
  ['# XOR: two lines (two neurons) are needed', PY_XOR],
  ['# combinations: every pair, every order', PY_COMB],
  ['# graphs: nodes and who they link to', PY_GRAPH],
  ['# the same graph as an adjacency matrix', PY_ADJ],
  ['# breadth-first search: ring by ring', PY_BFS],
  ['# depth-first search, and the cheapest path with costs', PY_DFS],
  ['# a directed acyclic graph: a tiny network', PY_DAG],
  ['# a tree: each question splits the data', PY_TREE],
  ['# counting: n yes/no choices give 2**n', PY_COUNT],
  ['# growth: how the work scales with n', PY_GROWTH],
  ['# hashing, modular arithmetic, collisions, induction', PY_HASH],
  ['# practice: solutions (each runs on its own)', PY_PRACTICE],
];
const HEAD = 'import numpy as np\n\n';
const code = HEAD + parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = HEAD.split('\n').length;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- the graph A–F
const POS: Record<string, [number, number]> = {
  A: [36, 44], B: [146, 44], C: [36, 152], D: [146, 152], E: [236, 98], F: [310, 98],
};
const NAMES = Object.keys(POS);
const EDGES: [string, string][] = [['A', 'B'], ['A', 'C'], ['B', 'D'], ['C', 'D'], ['B', 'E'], ['D', 'E'], ['E', 'F']];
const linked = (p: string, q: string) => EDGES.some(([a, b]) => (a === p && b === q) || (a === q && b === p));
const NEIGH: Record<string, string[]> = { A: ['B', 'C'], B: ['A', 'D', 'E'], C: ['A', 'D'], D: ['B', 'C', 'E'], E: ['B', 'D', 'F'], F: ['E'] };
const RING: Record<string, number> = { A: 0, B: 1, C: 1, D: 2, E: 2, F: 3 };
const RING_TONE: Tone[] = ['a', 'hot', 'keep', 'null'];
const PATH = ['AB', 'BE', 'EF'];

function abGraph(o: {
  node?: (n: string) => Partial<GraphNode>;
  edge?: (p: string, q: string) => Partial<GraphEdge>;
  w?: number; h?: number; title?: string; caption?: string;
} = {}): string {
  return graph({
    w: o.w ?? 334, h: o.h ?? 196, title: o.title, caption: o.caption,
    nodes: NAMES.map((n) => ({ id: n, x: POS[n][0], y: POS[n][1], subUp: POS[n][1] < 60, ...o.node?.(n) })),
    edges: EDGES.map(([p, q]) => ({ from: p, to: q, ...o.edge?.(p, q) })),
  });
}

// ---------------------------------------------------------------- other diagrams
const TOKENS = ['The', 'cat', 'sat', 'on', 'mat'];
const TOK_POS = TOKENS.map((_, k): [number, number] => {
  const a = -Math.PI / 2 + (k * 2 * Math.PI) / 5;
  return [130 + 88 * Math.cos(a), 122 + 88 * Math.sin(a)];
});
const PAIRS: [number, number][] = [];
for (let i = 0; i < 5; i += 1) for (let j = i + 1; j < 5; j += 1) PAIRS.push([i, j]);

const XOR_ROWS = [[0, 0], [0, 1], [1, 0], [1, 1]];

// Weather data for the decision tree: rain, windy → what to wear.
const WEATHER: [number, number, string][] = [
  [1, 1, 'raincoat'], [1, 1, 'raincoat'], [1, 0, 'umbrella'], [1, 0, 'umbrella'],
  [0, 1, 't-shirt'], [0, 0, 't-shirt'], [0, 1, 't-shirt'], [0, 0, 't-shirt'],
];
/** The 4 different rows; each appears twice in WEATHER. */
const UNIQUE = WEATHER.filter(([r, w], i) => WEATHER.findIndex(([r2, w2]) => r2 === r && w2 === w) === i);
const wearTone = (w: string): Tone => (w === 'raincoat' ? 'hot' : w === 'umbrella' ? 'a' : 'keep');

// Three yes/no choices as a tree with 8 leaves.
function choiceTree(): string {
  const nodes: GraphNode[] = [{ id: 'r', x: 200, y: 22, label: 'start', box: 58, tone: 'b' }];
  const edges: GraphEdge[] = [];
  const xs = (d: number, i: number) => (400 / 2 ** d) * (i + 0.5);
  for (let d = 1; d <= 3; d += 1) {
    for (let i = 0; i < 2 ** d; i += 1) {
      const id = i.toString(2).padStart(d, '0');
      nodes.push({ id, x: xs(d, i), y: 22 + d * 62, tone: d === 3 ? 'keep' : '' });
      edges.push({ from: d === 1 ? 'r' : id.slice(0, -1), to: id, label: id.slice(-1) });
    }
  }
  return graph({ w: 400, h: 230, r: 18, nodes, edges, title: '3 choices → 8 outcomes' });
}

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const DM_QA = [
  card('1. What is Jaccard similarity, and where is it used?', 'Shared items divided by all distinct items: two documents share 2 of 6 words, so 0.33 (step 1). Used to find near-duplicate documents, compare tag sets, and score how well a search result matches.'),
  card('2. Why can’t one neuron learn XOR?', 'XOR is 1 when exactly one input is 1. No single straight line splits those points, and one neuron draws one line. Two lines, a hidden layer of two neurons, solve it (step 3). This is why networks need hidden layers.'),
  card('3. Combinations vs permutations?', 'Combinations ignore order, permutations count it. Pairs of 5 tokens: C(5, 2) = 10; orders of 5: 5! = 120 (step 4). Pairs grow like n² / 2: 499,500 for 1,000 tokens, which is why attention gets expensive on long texts.'),
  card('4. How do you store a graph, and the trade-off?', 'An adjacency list maps each node to its neighbours: small for sparse graphs. An adjacency matrix is n × n with a 1 per edge: 14 ones for 7 edges, symmetric when edges go both ways (step 6). Matrices are fast to check and suit GPUs, but use n² memory.'),
  card('5. BFS vs DFS?', 'BFS uses a queue and visits ring by ring, so it finds the fewest hops: A to F in 3 (step 7). DFS uses a stack or recursion and goes deep first: A B D C E F (step 8). Both cost O(nodes + edges).'),
  card('6. How do you find the cheapest path?', 'Dijkstra: keep a heap of nodes by cost, always expand the cheapest, update neighbours when a path through it is cheaper. A to F costs 6 by A C D E F, while BFS’s 3-hop path costs 11 (step 8). Needs non-negative costs.'),
  card('7. What is a DAG, and why does deep learning care?', 'A directed acyclic graph: edges have a direction and there are no loops. A network’s computation is a DAG, so it can be run in topological order forward and differentiated in reverse order backward (step 9). A data pipeline with a loop has no valid order (practice 4).'),
  card('8. How does a decision tree relate to trees in maths?', 'Each inner node asks a yes/no question, each leaf gives an answer. Depth d allows at most 2ᵈ leaves; the weather tree needed depth 2 and 3 leaves (step 10).'),
  card('9. Why do counts like 2ⁿ matter?', 'n yes/no choices give 2ⁿ outcomes: 2⁴⁰ ≈ 1.1 trillion (step 11). Trying every subset of features or every word sequence is impossible, so AI uses greedy choices, beam search and sampling instead.'),
  card('10. Explain Big-O with examples.', 'How work grows with input size n, ignoring constants. Binary search O(log n): 30 steps for a billion items; sorting O(n log n); comparing all pairs O(n²); all subsets O(2ⁿ) (step 12). Interviewers expect the Big-O of every solution you write.'),
  card('11. How does a hash table give fast lookups, and what about collisions?', 'It stores key k in bucket hash(k) mod n, so a lookup jumps straight to one bucket. Collisions are certain once keys outnumber buckets (pigeonhole) and likely much earlier (birthday problem: 23 people, 50.7 percent); tables keep a list per bucket and resize when they get about 75 percent full (step 13).'),
  card('12. How would you prove a formula for every n?', 'By induction: show it holds for n = 1, then assume it for n and show it for n + 1. For 1 + … + n = n(n + 1)/2, adding n + 1 gives (n + 1)(n + 2)/2. Testing cases in code is evidence, not proof (step 13).'),
];

const DM_PRACTICE = [
  card('1. Jaccard by hand', '“the cat sat on the mat” vs “the dog sat on the log”, as sets of words. Which words are shared, how many distinct words in all, and what is the Jaccard score?'),
  card('2. Counting', 'How many pairs among 8 tokens? How many orders of 8 items? How many teams of 3 from 10 people?'),
  card('3. A truth table', 'You get wet when it rains AND you have NOT got an umbrella. Fill in all 4 rows.'),
  card('4. Order a pipeline', 'load → clean → train → evaluate. Find a valid order, then add “load waits for evaluate”. What happens?'),
  card('5. Growth', 'Worst-case steps to find one item among a thousand, a million and a billion, with linear search and with binary search.'),
  card('6. Birthday', 'What is the smallest group in which two people more likely than not share a birthday?'),
  card('7. Big powers', 'Compute 7¹⁰⁰ mod 13 without computing 7¹⁰⁰.'),
  card('8. Table size', 'How many buckets keep a hash table with 1,000 keys at most 75 percent full?'),
  card('9. Say it out loud', 'Explain to a web developer why a sat-nav does not just take the route with the fewest turns, and which algorithm it is close to.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '01-discrete-mathematics',
  code,
  factsTitle: 'Counts',
  factsFoot: 'Discrete maths works with things you can count: items, true/false values, links.',
  steps: [
  {
    label: 'Sets',
    title: 'Sets: collections with no repeats',
    kind: 'Concept',
    body: [
      'A <strong>set</strong> is a bag of distinct items: order does not matter and nothing appears twice. Take the words of two short documents: A = {the, cat, sat, mat} and B = {the, dog, sat, log}.',
      'The Venn diagram puts each word where it belongs. The overlap is the <strong>intersection</strong> <code>A & B</code> = {the, sat}: words in both. Everything inside either circle is the <strong>union</strong> <code>A | B</code>, 6 words. The left part alone is the <strong>difference</strong> <code>A - B</code> = {cat, mat}.',
      'Shared ÷ all words is the <strong>Jaccard similarity</strong>: 2 / 6 = 0.33. It is 1 when two sets are the same and 0 when they share nothing.',
    ],
    example: { title: 'Jaccard, by hand', steps: [
      'In both: the, sat → <strong>2</strong> words.',
      'In either: cat, mat, the, sat, dog, log → <strong>6</strong> words (the and sat count once).',
      '2 / 6 = <strong>0.33</strong>.',
    ] },
    note: { title: 'In AI', text: 'Jaccard on word sets is a quick way to find near-duplicate documents, which are removed from training data so a model does not memorise them.' },
    plain: [
      { term: 'set', means: 'A group of items with no order and no repeats.', everyday: 'The guest list for a party: each name once.', ai: 'The vocabulary of a model is a set of tokens.' },
      { term: 'intersection / union', means: 'Intersection: items in both sets. Union: items in at least one.', everyday: 'Friends you both have / everyone either of you knows.', ai: 'Shared words between two documents show how alike they are.' },
      { term: 'difference', means: 'Items in the first set but not in the second.', everyday: 'What is on your shopping list but not yet in the cart.', ai: 'Words in the test set the model never saw in training.' },
      { term: 'Jaccard similarity', means: 'Shared items divided by all items: 0 = nothing alike, 1 = the same.', everyday: 'Two playlists sharing 2 of 6 songs: 2 / 6 = 0.33.', ai: 'Used to find and remove near-duplicate training documents.' },
    ],
    lines: block(0),
    facts: [
      { label: '|A|', value: '4' },
      { label: '|B|', value: '4' },
      { label: '|A ∩ B|', value: '2', hot: true },
      { label: 'Jaccard', value: '0.33', hint: '2 / 6' },
    ],
    view: () => row(
      col(
        venn({ a: 'A', b: 'B', onlyA: ['cat', 'mat'], both: ['the', 'sat'], onlyB: ['dog', 'log'], title: 'two sets of words' }),
        table({ title: 'set operations', cols: ['name', 'Python', 'result'], wave: true,
          rows: [['intersection', 'A & B', '{the, sat}'], ['union', 'A | B', '6 words'], ['difference', 'A - B', '{cat, mat}'], ['Jaccard', '2 / 6', '0.33']],
          rowTone: (i) => (i === 0 ? 'a' : i === 3 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_SETS, 'python', 'sets.py'),
        output(OUT_SETS, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Logic',
    title: 'Logic: AND, OR, NOT on true and false',
    kind: 'Concept',
    body: [
      'In logic every value is <strong>1</strong> (true) or <strong>0</strong> (false). <strong>AND</strong> gives 1 only when both inputs are 1. <strong>OR</strong> gives 1 when at least one is. <strong>NOT</strong> flips one input.',
      'A <strong>truth table</strong> lists every combination of the inputs, one per row, with the result of each operation. With two inputs there are 4 rows. The green cells are the 1s: AND has one, OR has three.',
      'Every chip in a computer is built from these few operations, wired together by the billion.',
    ],
    example: { title: 'Read one row', steps: [
      'Row a = 1, b = 0.',
      'AND: both 1? No → <strong>0</strong>. OR: at least one 1? Yes → <strong>1</strong>. NOT a: flip 1 → <strong>0</strong>.',
      'In Python, <code>1 and 0</code> gives 0 and <code>1 or 0</code> gives 1, as in the output.',
    ] },
    note: { title: 'Rows', text: 'n inputs give 2ⁿ rows: 2 inputs give 4, 10 inputs already give 1,024. Counting like this comes back in the Counting step.' },
    plain: [
      { term: 'true / false (1 / 0)', means: 'The two values in logic; computers store them as 1 and 0.', everyday: 'A light that is on or off.', ai: 'A spam filter’s final answer: spam (1) or not (0).' },
      { term: 'AND / OR / NOT', means: 'AND: 1 only if both are 1. OR: 1 if at least one is 1. NOT: flips 1 and 0.', everyday: 'AND: you need a ticket and an ID. OR: cash or card works.', ai: 'Filters like “English AND longer than 50 words” when cleaning data.' },
      { term: 'truth table', means: 'A table with every combination of inputs and the answer for each.', everyday: 'A chart of every way two switches can be set.', ai: 'Shows exactly which inputs a small neuron can and cannot learn.' },
    ],
    lines: block(1),
    facts: [
      { label: 'Inputs', value: '2' },
      { label: 'Rows', value: '4', hint: '2²' },
      { label: 'AND = 1', value: '1 row', hot: true },
      { label: 'OR = 1', value: '3 rows' },
    ],
    view: () => row(
      table({ title: 'truth table', sub: '1 = true, 0 = false', cols: ['a', 'b', 'a AND b', 'a OR b', 'NOT a'], wave: true,
        rows: XOR_ROWS.map(([a, b]) => [a, b, a & b, a | b, 1 - a]),
        cellTone: (i, j) => {
          const [a, b] = XOR_ROWS[i];
          const v = [a, b, a & b, a | b, 1 - a][j];
          return j >= 2 && v === 1 ? 'keep' : '';
        },
        colTone: (j) => (j === 2 ? 'hot' : ''),
        caption: 'AND is 1 only in the last row.' }),
      col(
        codeBox(PY_LOGIC, 'python', 'logic.py'),
        output(OUT_LOGIC, { title: 'Output: a b | AND OR NOT', tone: (i) => (i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'XOR',
    title: 'XOR: the problem one neuron cannot solve',
    kind: 'Concept',
    body: [
      '<strong>XOR</strong> (“exclusive or”, <code>^</code> in Python) is 1 when the two inputs <em>differ</em>. Put the four input pairs on a grid: the green points are XOR = 1, the grey points XOR = 0.',
      'One neuron can only split the grid with <strong>one straight line</strong>. Try it: no single line puts both green points on one side and both grey points on the other.',
      'Two lines can. Line 1 (a + b = 0.5) cuts off (0, 0); line 2 (a + b = 1.5) cuts off (1, 1). XOR = 1 exactly in the band between them: “above line 1 AND below line 2”. Two lines means two neurons: a <strong>hidden layer</strong>.',
    ],
    example: { title: 'Check (1, 1)', steps: [
      'a + b = 2. Line 1: 2 > 0.5 → h1 = <strong>1</strong>.',
      'Line 2: 2 < 1.5? No → h2 = <strong>0</strong>.',
      'h1 AND h2 = 1 AND 0 = <strong>0</strong>, and 1 XOR 1 = 0. ✓',
    ] },
    note: { title: 'History', text: 'This limit, published in 1969, slowed neural-network research for years. Hidden layers plus backpropagation solved it.' },
    plain: [
      { term: 'XOR (exclusive or)', means: '1 when the two inputs differ, 0 when they are the same.', everyday: 'A hallway light with two switches: flip either one and it changes.', ai: 'The classic example a single neuron cannot learn.' },
      { term: 'neuron (one)', means: 'A unit that adds up weighted inputs and says yes when the sum passes a line.', everyday: 'A judge who scores entries and passes those above a cut-off.', ai: 'The building block of every neural network.' },
      { term: 'hidden layer', means: 'Neurons between the input and the output whose answers feed the next neurons.', everyday: 'Assistants who each check one thing before the boss decides.', ai: 'Two hidden neurons are enough to solve XOR; big models have many layers.' },
    ],
    lines: block(2),
    facts: [
      { label: '0 XOR 1', value: '1' },
      { label: '1 XOR 1', value: '0' },
      { label: 'One line', value: 'not enough' },
      { label: 'Lines needed', value: '2', hot: true },
    ],
    view: () => row(
      col(plane({ x: [-0.5, 1.5], y: [-0.5, 1.5], unit: 90, step: 0.5, padL: 30, title: 'XOR on a grid (a across, b up)',
        polys: [{ pts: [[-0.5, 1], [-0.5, 1.5], [0, 1.5], [1.5, 0], [1.5, -0.5], [1, -0.5]], tone: 'keep' }],
        paths: [
          { pts: [[-0.5, 1], [1, -0.5]], tone: 'a', dash: true },
          { pts: [[0, 1.5], [1.5, 0]], tone: 'a', dash: true },
        ],
        points: XOR_ROWS.map(([a, b]) => ({ at: [a, b] as [number, number], label: `(${a}, ${b})`, tone: (a ^ b ? 'keep' : 'b') as Tone, side: 'above' as const })) }),
      table({ title: 'two lines → XOR', cols: ['a', 'b', 'XOR', 'h1', 'h2', 'h1 AND h2'], wave: true,
        rows: XOR_ROWS.map(([a, b]) => {
          const h1 = +(a + b > 0.5), h2 = +(a + b < 1.5);
          return [a, b, a ^ b, h1, h2, h1 & h2];
        }),
        rowTone: (i) => (XOR_ROWS[i][0] ^ XOR_ROWS[i][1] ? 'keep' : ''),
        colTone: (j) => (j === 5 ? 'hot' : ''),
        caption: 'h1: a + b > 0.5. h2: a + b < 1.5. The last column matches XOR.' })),
      col(
        codeBox(PY_XOR, 'python', 'xor.py'),
        output(OUT_XOR, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Combinations',
    title: 'Combinations: every pair, every order',
    kind: 'Concept',
    body: [
      'Five tokens. How many different <strong>pairs</strong> can you pick? Each line in the diagram joins one pair, and there are <strong>10</strong>. Each of the 5 tokens pairs with 4 others, that is 5 × 4 = 20, but every pair was counted twice (cat–sat and sat–cat), so 20 / 2 = 10. In general <code>C(n, 2) = n(n − 1) / 2</code>.',
      'How many ways to put all five in <strong>order</strong>? 5 choices for the first place, 4 for the second, and so on: 5 × 4 × 3 × 2 × 1 = <strong>5! = 120</strong> (“5 factorial”).',
      'Pairs ignore order (a <em>combination</em>); orderings care about it (a <em>permutation</em>).',
    ],
    example: { title: 'Pairs of 1,000 tokens', steps: [
      'Each token pairs with 999 others: 1,000 × 999 = 999,000.',
      'Every pair counted twice: 999,000 / 2 = <strong>499,500</strong>, as <code>comb(1000, 2)</code> prints.',
      'That is about n² / 2: twice the tokens, four times the pairs.',
    ] },
    note: { title: 'In AI', text: 'Self-attention in a transformer compares every token with every other token, so its cost grows like n². Doubling the text length makes attention about four times more work.' },
    plain: [
      { term: 'combination', means: 'A choice of items where order does not matter.', everyday: 'Picking 2 friends to invite: Ana + Ben is the same as Ben + Ana.', ai: 'Attention scores every token against every other token, so the work grows with the number of pairs.' },
      { term: 'permutation', means: 'An arrangement where order matters.', everyday: 'Gold and silver medals: Ana–Ben differs from Ben–Ana.', ai: 'Word order changes the meaning, so models track positions.' },
      { term: 'factorial (n!)', means: 'n × (n − 1) × … × 1: the number of ways to put n items in order.', everyday: '5 books on a shelf can be ordered 5! = 120 ways.', ai: 'Why trying every order of steps or tokens is impossible.' },
    ],
    lines: block(3),
    facts: [
      { label: 'Pairs of 5', value: '10', hint: 'C(5, 2)', hot: true },
      { label: 'Orders of 5', value: '120', hint: '5!' },
      { label: 'Pairs of 1,000', value: '499,500' },
      { label: 'Growth', value: '≈ n² / 2' },
    ],
    view: () => row(
      graph({ w: 260, h: 230, r: 21, title: 'every pair = one line',
        nodes: TOKENS.map((tk, k) => ({ id: tk, x: TOK_POS[k][0], y: TOK_POS[k][1], tone: 'b' as Tone })),
        edges: PAIRS.map(([i, j]) => ({ from: TOKENS[i], to: TOKENS[j], tone: (i === 1 && j === 2 ? 'a' : '') as Tone })) }),
      table({ title: 'the 10 pairs', cols: ['first', 'second'], lead: (i) => String(i + 1), wave: true,
        rows: PAIRS.map(([i, j]) => [TOKENS[i], TOKENS[j]]),
        rowTone: (i) => (PAIRS[i][0] === 1 && PAIRS[i][1] === 2 ? 'a' : ''),
        gapAfter: [3, 6, 8] }),
      col(
        codeBox(PY_COMB, 'python', 'pairs.py'),
        output(OUT_COMB, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Graphs',
    title: 'Graphs: things and the links between them',
    kind: 'Concept',
    body: [
      'A <strong>graph</strong> is a set of <em>nodes</em> (here A to F) and <em>edges</em> that join pairs of them. Road maps, friendships, web links and molecules are all graphs.',
      'In Python the easiest way to store one is a dict from each node to its <strong>neighbours</strong>: <code>G["B"]</code> is ["A", "D", "E"]. The number of neighbours is the node’s <strong>degree</strong>. B has degree 3; F, at the end, has degree 1.',
      'Add up all the degrees: 2 + 3 + 2 + 3 + 3 + 1 = 14. Each edge has two ends, so it is counted twice: 14 / 2 = <strong>7 edges</strong>.',
    ],
    example: { title: 'Find B’s neighbours', steps: [
      'Look at the diagram: B has lines to A, D and E (blue).',
      'In the dict: <code>G["B"]</code> → ["A", "D", "E"], so degree <strong>3</strong>.',
      'The edge A–B also shows up in <code>G["A"]</code>: the link goes both ways.',
    ] },
    note: { title: 'In AI', text: 'Knowledge graphs feed facts to chatbots and search, and graph neural networks learn from molecules, road networks and social networks.' },
    plain: [
      { term: 'graph', means: 'Things (nodes) and the links between them (edges).', everyday: 'A metro map: stations joined by lines.', ai: 'Knowledge graphs, molecules and social networks are graphs.' },
      { term: 'node / edge', means: 'A node is one thing; an edge links two nodes.', everyday: 'People are nodes; a friendship is an edge.', ai: 'In a molecule, atoms are nodes and bonds are edges.' },
      { term: 'neighbour / degree', means: 'Neighbours are nodes linked to it; degree is how many there are.', everyday: 'Your direct friends, and how many you have.', ai: 'Graph models gather information from each node’s neighbours.' },
    ],
    lines: block(4),
    facts: [
      { label: 'Nodes', value: '6' },
      { label: 'Edges', value: '7', hint: '14 / 2' },
      { label: 'Degree of B', value: '3', hot: true },
      { label: 'Degree of F', value: '1' },
    ],
    view: () => row(
      col(abGraph({ title: 'a graph: 6 nodes, 7 edges',
        node: (n) => ({ tone: n === 'B' ? 'hot' : NEIGH.B.includes(n) ? 'b' : '', sub: `degree ${NEIGH[n].length}` }),
        edge: (p, q) => ({ tone: p === 'B' || q === 'B' ? 'hot' : '' }), h: 200 }),
      table({ title: 'G as a dict', cols: ['node', 'neighbours', 'degree'], key: 0, wave: true,
        rows: NAMES.map((n) => [n, NEIGH[n].join(', '), NEIGH[n].length]),
        rowTone: (i) => (NAMES[i] === 'B' ? 'b' : ''),
        caption: 'Degrees add up to 14 = 2 × 7 edges.' })),
      col(
        codeBox(PY_GRAPH, 'python', 'graph.py'),
        output(OUT_GRAPH, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Adjacency',
    title: 'A graph is also a matrix',
    kind: 'Concept',
    body: [
      'Make a 6 × 6 grid with one row and one column per node. Put a <strong>1</strong> where the row node and the column node are linked, 0 elsewhere. This is the <strong>adjacency matrix</strong>.',
      'Row B has 1s under A, D and E: its three neighbours, the same as <code>G["B"]</code>. Each row adds up to that node’s degree.',
      'The grid is <strong>symmetric</strong> (it equals its own transpose) because every link goes both ways: if B is linked to D, D is linked to B. Its 14 ones are the 7 edges, counted from both ends.',
    ],
    example: { title: 'Read the matrix', steps: [
      'Row B, column E: <strong>1</strong> → B and E are linked.',
      'Row E, column B: also <strong>1</strong> → symmetric.',
      'Row F: one 1, under E → F has degree <strong>1</strong>.',
    ] },
    note: { title: 'Why it matters', text: 'As a matrix, a graph can use everything from Linear Algebra. Graph neural networks multiply node features by this matrix, so each node collects information from its neighbours.' },
    plain: [
      { term: 'adjacency matrix', means: 'A grid with a 1 where row node and column node are linked, 0 elsewhere.', everyday: 'A mileage chart in a road atlas, but with 1 = road, 0 = none.', ai: 'Graph neural networks multiply this matrix by node features.' },
      { term: 'symmetric', means: 'The grid reads the same when you swap rows and columns.', everyday: 'If A is B’s neighbour, B is A’s neighbour.', ai: 'Undirected graphs give symmetric matrices; directed ones may not.' },
    ],
    lines: block(5),
    facts: [
      { label: 'Size', value: '6 × 6' },
      { label: 'Ones', value: '14', hint: '7 edges × 2' },
      { label: 'Row B', value: 'A, D, E', hot: true },
      { label: 'Symmetric', value: 'yes' },
    ],
    view: () => row(
      col(abGraph({ title: 'the graph',
        node: (n) => ({ tone: n === 'B' ? 'hot' : NEIGH.B.includes(n) ? 'b' : '' }),
        edge: (p, q) => ({ tone: p === 'B' || q === 'B' ? 'hot' : '' }), h: 186 }),
      table({ title: 'adjacency matrix', sub: '1 = linked', cols: NAMES, lead: (i) => NAMES[i], wave: true,
        rows: NAMES.map((p) => NAMES.map((q) => (linked(p, q) ? 1 : 0))),
        cellTone: (i, j) => (linked(NAMES[i], NAMES[j]) ? (i === 1 ? 'a' : 'keep') : ''),
        caption: 'Row B: 1s under A, D, E.' })),
      col(
        codeBox(PY_ADJ, 'python', 'adjacency.py'),
        output(OUT_ADJ, { title: 'Output', tone: (i) => (i === 1 || i === 7 ? 'a' : i === 6 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Search',
    title: 'Breadth-first search: ring by ring',
    kind: 'Step',
    body: [
      'How many hops from A to every other node? <strong>Breadth-first search</strong> (BFS) answers it with a <em>queue</em>: a line where you join at the back and leave from the front.',
      'Start with A in the queue. Take the front node, and put each neighbour you have not seen yet at the back, one hop further than the node you took. Repeat until the queue is empty. The trace table shows the queue after each node.',
      'So BFS visits ring by ring: A (0 hops), then B and C (1), then D and E (2), then F (3). The amber edges are a shortest path: <strong>A → B → E → F</strong>, 3 hops.',
    ],
    example: { title: 'The first three turns', steps: [
      'Take A. New neighbours B, C → distance 1. Queue: [B, C].',
      'Take B. A is seen; D, E are new → distance 2. Queue: [C, D, E].',
      'Take C. A and D are seen; nothing new. Queue: [D, E].',
    ] },
    note: { title: 'In AI', text: 'Searching a graph is how classic AI plans moves and finds routes, and how agents explore the possible actions from where they are.' },
    plain: [
      { term: 'breadth-first search (BFS)', means: 'Visit the start, then all nodes 1 hop away, then 2 hops, and so on.', everyday: 'Ripples spreading out from a stone dropped in water.', ai: 'Finds shortest routes and explores an agent’s possible moves.' },
      { term: 'queue', means: 'A line where items join at the back and leave from the front.', everyday: 'People waiting at a coffee shop.', ai: 'BFS keeps the nodes still to visit in a queue.' },
      { term: 'hop', means: 'One step along one edge.', everyday: 'One train stop.', ai: 'Fewest hops = the shortest path in an unweighted graph.' },
    ],
    lines: block(6),
    facts: [
      { label: 'Ring 0', value: 'A' },
      { label: 'Ring 1', value: 'B, C' },
      { label: 'Ring 2', value: 'D, E' },
      { label: 'A → F', value: '3 hops', hot: true },
    ],
    view: () => row(
      col(
        abGraph({ title: 'hops from A',
          node: (n) => ({ tone: RING_TONE[RING[n]], sub: `${RING[n]} hop${RING[n] === 1 ? '' : 's'}` }),
          edge: (p, q) => ({ tone: PATH.includes(p + q) ? 'a' : '', dim: !PATH.includes(p + q) }), h: 200 }),
        table({ title: 'BFS trace', cols: ['take', 'new', 'queue after'], lead: (i) => String(i + 1), wave: true,
        rows: [['A', 'B, C', 'B C'], ['B', 'D, E', 'C D E'], ['C', '—', 'D E'], ['D', '—', 'E'], ['E', 'F', 'F'], ['F', '—', 'empty']],
        cellTone: (i, j) => (j === 1 && i !== 2 && i !== 3 && i !== 5 ? 'keep' : ''),
        colTone: (j) => (j === 2 ? 'hot' : ''),
        caption: 'Amber: a shortest path A → B → E → F, 3 hops.' }),
      ),
      col(
        codeBox(PY_BFS, 'python', 'bfs.py'),
        output(OUT_BFS, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'DFS + cheapest path',
    title: 'Depth-first search, and the cheapest path when edges cost',
    kind: 'Step',
    body: [
      '<strong>Depth-first search</strong> (DFS) is BFS’s twin: instead of ring by ring, it follows one branch as deep as it can, then backs up to the last fork. It uses a <em>stack</em> (last in, first out), or just recursion, which keeps that stack for you. From A it visits <strong>A, B, D, C, E, F</strong>: down A → B → D → C, then back to D for E, then F.',
      'Use BFS for the fewest hops; use DFS to visit everything, find cycles, or explore every option to the end (puzzles, file trees). Both take O(nodes + edges) time.',
      'Real routes have costs: minutes, metres, money. Give each edge a weight (the numbers on the drawing). Fewest hops is no longer cheapest: BFS’s A → B → E → F costs 4 + 5 + 2 = <strong>11</strong>. <strong>Dijkstra’s algorithm</strong> always grows the cheapest node found so far, using a heap (a priority queue), and finds A → C → D → E → F: 4 hops, but cost <strong>6</strong>.',
    ],
    example: { title: 'Dijkstra, the first moves', steps: [
      'Start: A costs 0. Neighbours: B 4, C 1.',
      'Cheapest is C (1). Through C: D = 1 + 2 = 3.',
      'Cheapest is D (3). Through D: B = 3 + 1 = 4 (no better), E = 3 + 1 = 4.',
      'Then B and E (4). Through E: F = 4 + 2 = <strong>6</strong>. Done: F costs 6.',
    ] },
    note: { title: 'Watch out', text: 'Dijkstra needs costs of 0 or more. With negative costs it can be wrong; Bellman-Ford handles them. Maps add a guess of the distance left (A* search) to look at fewer nodes.' },
    plain: [
      { term: 'depth-first search (DFS)', means: 'Follow one path as deep as it goes, then back up to the last fork and try the next.', everyday: 'Exploring a maze by keeping one hand on the wall.', ai: 'Walks syntax trees, checks dependency graphs for cycles.' },
      { term: 'stack / recursion', means: 'A stack: last in, first out. A function that calls itself keeps one on the call stack.', everyday: 'A pile of plates: you take the top one first.', ai: 'Deep recursion on big graphs can overflow; then use your own stack.' },
      { term: 'weighted graph', means: 'Each edge carries a number: a cost, a distance or a time.', everyday: 'A road map with minutes on every road.', ai: 'Route planning, network flows, knowledge graphs with strengths.' },
      { term: 'Dijkstra’s algorithm', means: 'Finds the cheapest path from one node to all others by always expanding the cheapest node found so far.', everyday: 'A sat-nav choosing the fastest route, not the one with fewest turns.', ai: 'Agents and planners pick the lowest-cost plan the same way.' },
    ],
    lines: block(7),
    facts: [
      { label: 'DFS order', value: 'A B D C E F' },
      { label: 'Fewest hops A → F', value: '3', hint: 'cost 11' },
      { label: 'Cheapest A → F', value: 'cost 6', hint: '4 hops', hot: true },
      { label: 'Path', value: 'A C D E F' },
    ],
    view: () => {
      const WT: Record<string, number> = { AB: 4, AC: 1, BD: 1, CD: 2, BE: 5, DE: 1, EF: 2 };
      const CHEAP = ['AC', 'CD', 'DE', 'EF'];
      const BEST: Record<string, number> = { A: 0, B: 4, C: 1, D: 3, E: 4, F: 6 };
      return row(
        col(
          abGraph({ title: 'edge costs, cheapest path from A in green',
            node: (n) => ({ sub: `cost ${BEST[n]}`, tone: n === 'F' ? 'keep' : '' }),
            edge: (p, q) => ({ label: String(WT[p + q]), tone: CHEAP.includes(p + q) ? 'keep' : PATH.includes(p + q) ? 'a' : '' }), h: 200 }),
          table({ title: 'two answers to “A to F”', cols: ['path', 'hops', 'cost'], lead: (i) => (i === 0 ? 'BFS' : 'Dijkstra'),
            rows: [['A B E F', 3, 11], ['A C D E F', 4, 6]], rowTone: (i) => (i === 1 ? 'keep' : 'a') }),
        ),
        col(
          codeBox(PY_DFS, 'python', 'dfs_dijkstra.py'),
          output(OUT_DFS, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : i === 3 ? 'a' : '') }),
        ),
      );
    },
  },
  {
    label: 'Directed',
    title: 'Directed graphs: the shape of a computation',
    kind: 'Concept',
    body: [
      'When every edge has a direction, the graph is <strong>directed</strong>. If you can never follow the arrows back to where you started, it is a <strong>DAG</strong>, a directed acyclic graph.',
      'A neural network is a DAG of operations. Here x and W go into a multiply, then + b, then ReLU, then the loss against the target t. The <strong>forward pass</strong> runs the nodes in an order where every input is ready before it is used (a <em>topological order</em>): mul = 1, add = 2, y = 2, loss = 1.',
      'The <strong>backward pass</strong> walks the same arrows in reverse and multiplies slopes along the way (the chain rule from Calculus). It ends with how much the loss changes per unit of each weight: <code>d_W = −4</code>, <code>d_b = −2</code>. PyTorch’s <code>loss.backward()</code> does exactly this on graphs with millions of nodes.',
    ],
    example: { title: 'Backward, step by step', steps: [
      'loss = (y − t)², so its slope in y is 2(y − t) = 2 × (2 − 3) = <strong>−2</strong>.',
      'ReLU passes the slope through when its input is positive (add = 2 > 0) → −2. The + b node passes it on too → d_b = <strong>−2</strong>.',
      'mul = W × x, so d_W = −2 × x = −2 × 2 = <strong>−4</strong>. Negative: raising W lowers the loss.',
    ] },
    note: { title: 'No cycles', text: 'If an output fed back into its own input, there would be no first node to run. Recurrent networks get around this by unrolling time into a longer DAG.' },
    plain: [
      { term: 'directed graph', means: 'A graph whose edges are one-way arrows.', everyday: 'One-way streets.', ai: 'Data flows one way through a neural network.' },
      { term: 'DAG', means: 'Directed acyclic graph: arrows with no loop back to where you started.', everyday: 'A recipe: steps in an order, never back to step 1.', ai: 'Every PyTorch model is run as a DAG of operations.' },
      { term: 'topological order', means: 'An order where each node comes after all the nodes it needs.', everyday: 'Socks before shoes.', ai: 'The forward pass runs the operations in this order.' },
      { term: 'forward / backward pass', means: 'Forward: compute the output. Backward: send slopes back to see how each input changes the loss.', everyday: 'Bake the cake, then work back to which ingredient made it too sweet.', ai: '<code>loss.backward()</code> does the backward pass for you.' },
    ],
    lines: block(8),
    facts: [
      { label: 'Nodes', value: '8' },
      { label: 'Cycles', value: '0', hint: 'a DAG' },
      { label: 'loss', value: '1.0' },
      { label: 'd_W', value: '−4.0', hot: true },
    ],
    view: () => row(
      col(
        graph({ w: 470, h: 196, title: 'forward → (values), backward ← (rose)',
          nodes: [
            { id: 'x', x: 30, y: 34, tone: 'b', sub: '2.0' },
            { id: 'W', x: 30, y: 130, tone: 'b', sub: '0.5' },
            { id: 'mul', x: 128, y: 82, box: 62, label: 'W·x', sub: '1.0', subUp: true },
            { id: 'b', x: 212, y: 160, tone: 'b', sub: '1.0' },
            { id: 'add', x: 226, y: 82, box: 62, label: '+ b', sub: '2.0', subUp: true },
            { id: 'relu', x: 326, y: 82, box: 62, label: 'ReLU', sub: 'y = 2.0', subUp: true },
            { id: 't', x: 412, y: 160, tone: 'b', sub: '3.0' },
            { id: 'loss', x: 428, y: 82, box: 70, label: 'loss', tone: 'null', sub: '1.0', subUp: true },
          ],
          edges: [
            { from: 'x', to: 'mul', dir: true }, { from: 'W', to: 'mul', dir: true, tone: 'null', label: '−4' },
            { from: 'mul', to: 'add', dir: true }, { from: 'b', to: 'add', dir: true, tone: 'null', label: '−2' },
            { from: 'add', to: 'relu', dir: true }, { from: 'relu', to: 'loss', dir: true }, { from: 't', to: 'loss', dir: true },
          ] }),
        table({ title: 'forward and backward', cols: ['node', 'forward value', 'slope of loss (backward)'], wave: true,
          rows: [['mul = W·x', '0.5 × 2 = 1.0', '−2 × x = −4 (for W)'], ['add = mul + b', '1 + 1 = 2.0', '−2 (for b)'], ['y = ReLU(add)', '2.0', '−2 × 1 = −2'], ['loss = (y − t)²', '(2 − 3)² = 1.0', '2 × (2 − 3) = −2']],
          colTone: (j) => (j === 2 ? 'null' : ''), rowTone: (i) => (i === 0 ? 'a' : '') }),
      ),
      col(
        codeBox(PY_DAG, 'python', 'dag.py'),
        output(OUT_DAG, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Trees',
    title: 'Trees: graphs that branch',
    kind: 'Concept',
    body: [
      'A <strong>tree</strong> is a graph with no loops, grown from one <em>root</em>. Each inner node asks a question, each answer is a branch, and each <em>leaf</em> at the bottom holds a result.',
      'This is a real <strong>decision tree</strong>, learned by scikit-learn from the 8 rows in the table. It found that “rain?” splits the data best: no rain → always t-shirt. With rain, “windy?” decides between raincoat and umbrella. Depth 2, 3 leaves.',
      'To predict, start at the root and follow the answers down: (rain = 1, windy = 0) → umbrella. A tree of depth d has at most <strong>2ᵈ</strong> leaves, so 20 yes/no questions can tell a million cases apart.',
    ],
    example: { title: 'Predict (rain 0, windy 1)', steps: [
      'Root: rain? 0 → take the “no” branch.',
      'That branch is a leaf: <strong>t-shirt</strong>. Wind is never asked.',
      'The model prints <code>t-shirt</code> for [0, 1], as in the output.',
    ] },
    note: { title: 'In AI', text: 'Decision trees, and forests of hundreds of them (random forests, XGBoost), are still among the best models for table-shaped data such as prices, sales and fraud checks.' },
    plain: [
      { term: 'tree', means: 'A graph that branches with no loops: one root, then branches, then leaves.', everyday: 'A family tree, or folders inside folders.', ai: 'Decision trees, parse trees and file systems.' },
      { term: 'root / leaf', means: 'The root is the top node; a leaf has no children and holds the answer.', everyday: 'The first question in “20 questions” / the final guess.', ai: 'Each leaf of a decision tree is one prediction.' },
      { term: 'decision tree', means: 'A tree of yes/no questions about the data that ends in an answer.', everyday: '“Is it raining? Then is it windy?” → what to wear.', ai: 'Random forests and XGBoost combine hundreds of them.' },
    ],
    lines: block(9),
    facts: [
      { label: 'Rows', value: '8' },
      { label: 'Depth', value: '2' },
      { label: 'Leaves', value: '3', hot: true },
      { label: 'Max leaves at depth d', value: '2ᵈ' },
    ],
    view: () => row(
      graph({ w: 330, h: 206, title: 'the learned tree',
        nodes: [
          { id: 'rain', x: 200, y: 18, box: 76, label: 'rain?', tone: 'b' },
          { id: 'tee', x: 280, y: 96, box: 84, label: 't-shirt', tone: 'keep', sub: '4 rows' },
          { id: 'wind', x: 120, y: 96, box: 76, label: 'windy?', tone: 'b' },
          { id: 'coat', x: 50, y: 168, box: 88, label: 'raincoat', tone: 'hot', sub: '2 rows' },
          { id: 'umb', x: 180, y: 168, box: 88, label: 'umbrella', tone: 'a', sub: '2 rows' },
        ],
        edges: [
          { from: 'rain', to: 'wind', dir: true, label: 'yes' }, { from: 'rain', to: 'tee', dir: true, label: 'no' },
          { from: 'wind', to: 'coat', dir: true, label: 'yes' }, { from: 'wind', to: 'umb', dir: true, label: 'no' },
        ] }),
      table({ title: 'training data', sub: '8 rows', cols: ['rain', 'windy', 'wear', 'rows'], wave: true,
        rows: UNIQUE.map(([r, w, x]) => [r, w, x, '× 2']),
        cellTone: (i, j) => (j === 2 ? wearTone(UNIQUE[i][2]) : ''),
        caption: 'Each of these 4 rows appears twice in X and y.' }),
    ) + row(
      codeBox(PY_TREE, 'python', 'tree.py'),
      output(OUT_TREE, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : i === 9 ? 'a' : '') }),
    ),
  },
  {
    label: 'Counting',
    title: 'Counting: choices multiply fast',
    kind: 'Concept',
    body: [
      'Each yes/no choice <strong>doubles</strong> the number of outcomes. One choice: 2. Two: 4. Three: 8, the leaves of the tree, from 000 to 111. With n choices there are <strong>2ⁿ</strong>.',
      'This is the <em>multiplication rule</em>: if one choice has a options and the next has b, together they have a × b. It is why 10 yes/no choices already give 1,024 outcomes and 40 give over a trillion.',
      'A language model picks one of about 50,000 tokens at every step, so there are 50,000¹⁰ ≈ <strong>10⁴⁷</strong> different 10-token texts. Nobody can check them all, which is why models build text one token at a time.',
    ],
    example: { title: 'Multiply the options', steps: [
      'Shirt (3 colours) × trousers (2) × shoes (2) = <strong>12</strong> outfits.',
      '3 yes/no choices: 2 × 2 × 2 = <strong>8</strong>.',
      '20 yes/no choices: 2²⁰ = <strong>1,048,576</strong>, about a million.',
    ] },
    note: { title: 'Bits', text: 'A bit is one yes/no choice, so n bits can store 2ⁿ different values. A 32-bit number has 2³² ≈ 4.3 billion possible values.' },
    plain: [
      { term: 'multiplication rule', means: 'If one choice has a options and the next has b, together they have a × b.', everyday: '3 shirts × 2 trousers = 6 outfits.', ai: '50,000 possible tokens at each of 10 steps: 50,000¹⁰ sentences.' },
      { term: '2ⁿ', means: '2 multiplied by itself n times: the outcomes of n yes/no choices.', everyday: '3 coin flips: 2 × 2 × 2 = 8 results.', ai: 'n binary features can be set 2ⁿ ways.' },
    ],
    lines: block(10),
    facts: [
      { label: '2¹⁰', value: '1,024' },
      { label: '2²⁰', value: '≈ 1 million' },
      { label: '2⁴⁰', value: '≈ 1.1 trillion' },
      { label: '50,000¹⁰', value: '≈ 10⁴⁷', hot: true },
    ],
    view: () => row(
      col(choiceTree(),
      table({ title: 'n choices', cols: ['n', '2ⁿ outcomes'], wave: true,
        rows: [[1, '2'], [2, '4'], [3, '8'], [10, '1,024'], [20, '1,048,576'], [40, '1,099,511,627,776']],
        rowTone: (i) => (i === 2 ? 'keep' : i === 5 ? 'a' : ''), gapAfter: [2] })),
      col(
        codeBox(PY_COUNT, 'python', 'count.py'),
        output(OUT_COUNT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Big-O',
    title: 'Big-O: how the work grows',
    kind: 'Why it matters',
    body: [
      'Here are five ways the work can grow with the input size <strong>n</strong> (the number of items), from slow-growing to explosive. <strong>log n</strong>: one more step each time n doubles, like finding a word in a dictionary by halving. <strong>n</strong>: one step per item, like reading every page. <strong>n log n</strong>: about log n rounds over all n items, the cost of good sorting. <strong>n²</strong>: every item paired with every item, like attention. <strong>2ⁿ</strong>: every yes/no combination, so it doubles with each extra item.',
      'For small n they are close: at n = 4 they are 2, 4, 8, 16 and 16. 2ⁿ leaves the chart soon after n = 5. At n = 40, n log n is 213 and n² is 1,600, but 2ⁿ is over a trillion.',
      'Writing <strong>O(log n)</strong>, <strong>O(n)</strong>, <strong>O(n²)</strong> and so on is called <strong>Big-O</strong> notation. It ignores the small details and tells you the one thing that matters: will the code still finish when the data is a thousand times bigger?',
    ],
    plain: [
      { term: 'Big-O', means: 'A label for how fast the work grows as the input grows.', everyday: '“Twice the guests, twice the dishes” is O(n).', ai: 'It tells you if training or a data step still finishes on 1,000 × more data.' },
      { term: 'log n', means: 'How many times you can halve n before 1 is left.', everyday: '1,000 pages: about 10 halvings to reach the right page.', ai: 'Search trees and sorted indexes find an item in about log n steps.' },
      { term: 'exponential (2ⁿ)', means: 'Each extra item doubles the work.', everyday: 'n light switches have 2ⁿ on/off patterns: 10 switches, 1,024.', ai: 'Trying every subset of features or every word sequence is out of reach.' },
    ],
    example: { title: 'Data ×10', steps: [
      'O(log n): only about 3 more steps. O(n): 10 × more work, 1 second becomes 10 seconds.',
      'O(n²): 100 × more work. 1 second becomes almost 2 minutes.',
      'O(2ⁿ) from n = 30 to n = 40: 1,024 × more work, for only 10 more items.',
    ] },
    note: { title: 'Rule of thumb', text: 'O(log n), O(n) and O(n log n) (good sorting) scale to billions of items. O(n²) is fine up to tens of thousands. O(2ⁿ) is hopeless past about 40.' },
    lines: block(11),
    facts: [
      { label: 'log n at 40', value: '5.3', hint: 'O(log n)' },
      { label: 'n log n at 40', value: '213', hint: 'O(n log n)' },
      { label: 'n² at 40', value: '1,600', hint: 'O(n²)' },
      { label: '2ⁿ at 40', value: '≈ 1.1 trillion', hot: true },
    ],
    view: () => row(
      plane({ x: [0, 16], y: [0, 40], unit: 20, unitY: 5.6, step: 4, stepY: 10, padL: 30, title: 'work for input size n',
        paths: [
          { pts: fn((x) => Math.log2(Math.max(x, 1)), 1, 14), tone: 'b' },
          { pts: fn((x) => x, 0, 14), tone: 'keep' },
          { pts: fn((x) => x * Math.log2(x), 1, 11.39), tone: 'hot' },
          { pts: fn((x) => x * x, 0, Math.sqrt(40)), tone: 'a' },
          { pts: fn((x) => 2 ** x, 0, Math.log2(40)), tone: 'null' },
        ],
        points: [
          { at: [14, Math.log2(14)], label: 'log n', tone: 'b' },
          { at: [14, 14], label: 'n', tone: 'keep' },
          { at: [11.39, 11.39 * Math.log2(11.39)], label: 'n log n', tone: 'hot' },
          { at: [Math.sqrt(40), 40], label: 'n²', tone: 'a' },
          { at: [Math.log2(40), 40], label: '2ⁿ', tone: 'null', side: 'left' },
        ] }),
      table({ title: 'the work at bigger n', cols: ['n', 'log n', 'n log n', 'n²', '2ⁿ'], wave: true,
        rows: [[4, 2, 8, 16, 16], [10, 3.3, 33, 100, '1,024'], [20, 4.3, 86, 400, '1,048,576'], [30, 4.9, 147, 900, '1,073,741,824'], [40, 5.3, 213, '1,600', '1,099,511,627,776']],
        cellTone: (i, j) => (j === 4 && i >= 2 ? 'null' : j === 3 ? 'a' : j === 0 ? 'keep' : ''),
        caption: 'The first row is from the chart; the rest from the code.' }),
    ) + row(
      codeBox(PY_GROWTH, 'python', 'growth.py'),
      output(OUT_GROWTH, { title: 'Output: n, log n, n log n, n², 2ⁿ', tone: (i) => (i === 3 ? 'null' : '') }),
    ),
  },
  {
    label: 'Hashing & proofs',
    title: 'Modular arithmetic, hashing, the pigeonhole and birthday problems, induction',
    kind: 'Concept',
    body: [
      'The remainder operator <strong>mod</strong> wraps numbers around like a clock: 17 mod 5 = 2, −3 mod 5 = 2, and pow(3, 200, 7) = 2 without ever computing 3²⁰⁰. A <strong>hash table</strong> puts each key in bucket hash(key) mod n; Python dicts and sets work this way, which is why lookups take about the same time however big they get.',
      'The <strong>pigeonhole principle</strong>: 10 keys in 8 buckets must put at least 2 in one bucket; here 4 keys landed in a bucket that was already used. The <strong>birthday problem</strong> shows collisions come sooner than you expect: 23 people give a 50.7 percent chance that two share a birthday, 50 people 97 percent. 100,000 ids in 2³² slots collide with probability 0.69; in 2⁶⁴ slots, 2.7e−10.',
      '<strong>Induction</strong> proves a statement for every n: show it holds for n = 1, then show that if it holds for n it holds for n + 1. For 1 + 2 + … + n = n(n + 1)/2, adding n + 1 to both sides gives (n + 1)(n + 2)/2. Code can check cases (1, 5, 10, 100), but only the proof covers all of them.',
    ],
    example: { title: 'Birthday maths', steps: [
      'Chance all n differ = 365/365 × 364/365 × … × (365 − n + 1)/365.',
      'Chance of a shared one = 1 − that.',
      'n = 23 → 0.507.',
      'Rule of thumb: collisions start near √N items for N slots.',
    ] },
    note: { title: 'In AI', text: 'Hashing powers feature hashing for huge vocabularies, MinHash and locality-sensitive hashing for finding near-duplicate documents in training data, cache keys for LLM responses and content hashes for incremental re-indexing (10 RAG, 18 RAG Knowledge Assistant). The birthday bound tells you how long an id must be to avoid clashes.' },
    plain: [
      { term: 'modulo', means: 'The remainder after division.', everyday: 'A clock: 3 hours after 11 is 2.', ai: 'Hash buckets.' },
      { term: 'pigeonhole principle', means: 'More items than boxes means some box holds two.', everyday: '13 people, 12 months: two share a birth month.', ai: 'Collisions are guaranteed.' },
      { term: 'induction', means: 'Prove a base case and the step from n to n + 1.', everyday: 'Climbing a ladder: the first rung, then each next one.', ai: 'Proving loops and recursions correct.' },
    ],
    lines: block(12),
    facts: [
      { label: '17 mod 5', value: '2' },
      { label: '10 keys, 8 buckets', value: '4 collisions' },
      { label: '23 people', value: '50.7 percent share a birthday', hot: true },
      { label: '100,000 ids in 2³²', value: '0.69 chance of a clash' },
    ],
    view: () => row(
      table({ title: 'birthday problem', cols: ['chance of a shared birthday'], lead: (i) => ['23 people', '50 people'][i],
        rows: [['0.507'], ['0.970']], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_HASH, 'python', 'hashing.py'), output(OUT_HASH, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about discrete maths and graphs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'In coding rounds, graph questions are mostly 5 and 6 (BFS, DFS, cheapest path) and 10 (Big-O). Be ready to write BFS from memory in about ten lines.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'BFS finds the fewest hops, not the lowest cost. Saying “BFS gives the shortest path” on a weighted graph is a classic wrong answer: step 8 shows 3 hops costing 11 against 4 hops costing 6.' },
    view: () => row(col(...DM_QA.slice(0, 6)), col(...DM_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (the last part of the code panel); they run on their own.',
      'Exercise 4 is what tools such as Airflow and PyTorch do for you: put steps in an order where every step runs after the ones it needs. A loop makes that impossible, and the tool says so.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand, drawing the sets or the graph.',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one thing and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Write DFS without recursion, using a list as a stack. Then use it to detect a cycle in the pipeline of exercise 4 yourself, without graphlib.' },
    lines: block(13),
    view: () => row(
      col(...DM_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'hot' : i === 7 ? 'drop' : '') })),
    ),
  },
  ],
};
