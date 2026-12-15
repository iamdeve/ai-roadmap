// 02 · Data Structures & Algorithms: Big-O in plain words, arrays, linked
// lists, stacks, queues, hash tables, binary search, merge sort, recursion,
// dynamic programming (stairs, edit distance), heaps, interview patterns (hash map,
// two pointers, sliding window), binary search trees and BFS, how to pick a
// structure, then ten interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: a list as boxes with indexes, nodes and
// pointers, trace tables, a real call tree and DP grid. Every output below
// was printed by Python 3.11 on this Mac (run, not typed). Timings are from
// one run and change from machine to machine; the ratios are what matter. The
// patterns, trees and practice parts ran on Python 3.13.

import type { Lesson } from '../types';
import { callout, cells, code as codeBox, col, fn, graph, output, plane, row, table } from '../views';
import type { GraphEdge, GraphNode, Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_STEPS = `import math
for n in [8, 1_000, 1_000_000]:
    log_n = math.log2(n)
    print(f"n = {n:,}")
    print(f"  log n   {log_n:,.0f}")
    print(f"  n log n {n * log_n:,.0f}")
    print(f"  n²      {n * n:,}")`;
const OUT_STEPS = `n = 8
  log n   3
  n log n 24
  n²      64
n = 1,000
  log n   10
  n log n 9,966
  n²      1,000,000
n = 1,000,000
  log n   20
  n log n 19,931,569
  n²      1,000,000,000,000`;

const PY_ARRAY = `from timeit import timeit
a = list(range(1_000_000))
print(a[0], a[500_000], a[-1])
end = timeit(lambda: a.append(7), number=1000)
front = timeit(lambda: a.insert(0, 7), number=1000)
print(f"append:    {end / 1000 * 1e6:.2f} µs each")
print(f"insert(0): {front / 1000 * 1e6:.2f} µs each")`;
const OUT_ARRAY = `0 500000 999999
append:    0.25 µs each
insert(0): 1282.57 µs each`;

const PY_LINKED = `class Node:
    def __init__(self, value, next=None):
        self.value, self.next = value, next
head = Node("cat", Node("sat", Node("mat")))
head = Node("the", head)    # add at front
node, hops = head, 0
while node.value != "mat":  # walk to it
    node, hops = node.next, hops + 1
print(hops)
node, items = head, []
while node:
    items.append(node.value)
    node = node.next
print(items)`;
const OUT_LINKED = `3
['the', 'cat', 'sat', 'mat']`;

const PY_STACK = `def balanced(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)          # push
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False          # no match
        print(ch, stack)
    return not stack
print(balanced("{[()]}"))
print(balanced("([)]"))`;
const OUT_STACK = `{ ['{']
[ ['{', '[']
( ['{', '[', '(']
) ['{', '[']
] ['{']
} []
True
( ['(']
[ ['(', '[']
False`;

const PY_QUEUE = `from collections import deque
from timeit import timeit
q = deque(["req1", "req2"])
q.append("req3")                 # join at the back
print(q.popleft(), list(q))      # leave from the front
lst, dq = list(range(100_000)), deque(range(100_000))
t1 = timeit(lambda: lst.pop(0), number=10_000) / 10_000
t2 = timeit(dq.popleft, number=10_000) / 10_000
print(f"list.pop(0):     {t1 * 1e6:.3f} µs")
print(f"deque.popleft(): {t2 * 1e6:.3f} µs")`;
const OUT_QUEUE = `req1 ['req2', 'req3']
list.pop(0):     28.944 µs
deque.popleft(): 0.056 µs`;

const PY_HASH = `def bucket(key, size=8):
    return sum(ord(c) for c in key) % size
words = ["cat", "dog", "sun", "map", "act", "pen"]
print([bucket(w) for w in words])
table = [[] for _ in range(8)]
for count, w in enumerate(words, 1):
    table[bucket(w)].append((w, count))
print(table[bucket("act")])     # one bucket only`;
const OUT_HASH = `[0, 2, 6, 6, 0, 3]
[('cat', 1), ('act', 5)]`;

const PY_BSEARCH = `nums = [3, 8, 12, 17, 21, 26, 30, 34, 37, 41, 45, 50, 55, 61, 68, 72]
def search(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        print(lo, mid, hi, nums[mid])
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1     # right half
        else:
            hi = mid - 1     # left half
    return -1
print(search(nums, 37))`;
const OUT_BSEARCH = `0 7 15 34
8 11 15 50
8 9 10 41
8 8 8 37
8`;

const PY_MERGE = `def merge_sort(xs):
    if len(xs) <= 1:
        return xs
    mid = len(xs) // 2
    left = merge_sort(xs[:mid])
    right = merge_sort(xs[mid:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    merged = out + left[i:] + right[j:]
    print(left, right, "→", merged)
    return merged
print(merge_sort([38, 27, 43, 3, 9, 82, 10, 5]))`;
const OUT_MERGE = `[38] [27] → [27, 38]
[43] [3] → [3, 43]
[27, 38] [3, 43] → [3, 27, 38, 43]
[9] [82] → [9, 82]
[10] [5] → [5, 10]
[9, 82] [5, 10] → [5, 9, 10, 82]
[3, 27, 38, 43] [5, 9, 10, 82] → [3, 5, 9, 10, 27, 38, 43, 82]
[3, 5, 9, 10, 27, 38, 43, 82]`;

const PY_FIB = `from functools import lru_cache
calls = 0
def fib(n):
    global calls
    calls += 1
    return n if n < 2 else fib(n - 1) + fib(n - 2)
print(fib(5), calls)
calls = 0
print(fib(25), calls)
@lru_cache
def fib_memo(n):
    return n if n < 2 else fib_memo(n - 1) + fib_memo(n - 2)
print(fib_memo(25), fib_memo.cache_info().misses)`;
const OUT_FIB = `5 15
75025 242785
75025 26`;

const PY_STAIRS = `def climb(n):
    ways = [0] * (n + 1)
    ways[0] = ways[1] = 1   # known answers
    for i in range(2, n + 1):
        ways[i] = ways[i - 1] + ways[i - 2]
    return ways
print(climb(8))
print(climb(8)[-1])
print(climb(50)[-1])`;
const OUT_STAIRS = `[1, 1, 2, 3, 5, 8, 13, 21, 34]
34
20365011074`;

const PY_DP = `def edit_distance(a, b):
    D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        D[i][0] = i
    for j in range(len(b) + 1):
        D[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            D[i][j] = min(D[i - 1][j] + 1,         # delete
                          D[i][j - 1] + 1,         # insert
                          D[i - 1][j - 1] + cost)  # keep / replace
    return D
D = edit_distance("kitten", "sitting")
for r in D:
    print(r)
print(D[-1][-1])`;
const OUT_DP = `[0, 1, 2, 3, 4, 5, 6, 7]
[1, 1, 2, 3, 4, 5, 6, 7]
[2, 2, 1, 2, 3, 4, 5, 6]
[3, 3, 2, 1, 2, 3, 4, 5]
[4, 4, 3, 2, 1, 2, 3, 4]
[5, 5, 4, 3, 2, 2, 3, 4]
[6, 6, 5, 4, 3, 3, 2, 3]
3`;

const PY_HEAP = `import heapq
probs = {"the": 0.05, "cat": 0.41, "dog": 0.22,
         "sat": 0.02, "a": 0.18, "mat": 0.12}
heap = []
for tok, p in probs.items():
    heapq.heappush(heap, (p, tok))
print([tok for p, tok in heap])
print(heapq.heappop(heap))
print(heapq.nlargest(3, probs, key=probs.get))`;
const OUT_HEAP = `['sat', 'the', 'mat', 'cat', 'a', 'dog']
(0.02, 'sat')
['cat', 'dog', 'a']`;

const PY_PICK = `from timeit import timeit
words = [f"w{i}" for i in range(1_000_000)]
as_set = set(words)
for name, box in [("list", words), ("set", as_set)]:
    t = timeit(lambda: "w999999" in box, number=20) / 20
    print(f"{name:4} {t * 1e6:10.2f} µs")`;
const OUT_PICK = `list   20905.94 µs
set        0.26 µs`;

const PY_TWO = `nums, target = [2, 7, 11, 15], 9

seen = {}                              # two-sum: one pass with a dict
for i, x in enumerate(nums):
    if target - x in seen:
        print("dict:", seen[target - x], i)
        break
    seen[x] = i

lo, hi = 0, len(nums) - 1              # two pointers on a sorted list
while lo < hi:
    s = nums[lo] + nums[hi]
    print(f"  lo={lo} hi={hi} sum={s}")
    if s == target:
        print("pointers:", lo, hi)
        break
    if s < target:
        lo += 1
    else:
        hi -= 1

sales = [4, 2, 12, 3, 8, 1, 9]         # sliding window: best 3 in a row
win = best = sum(sales[:3])
for i in range(3, len(sales)):
    win += sales[i] - sales[i - 3]     # add the new day, drop the oldest
    best = max(best, win)
print("best 3 days:", best)`;
const OUT_TWO = `dict: 0 1
  lo=0 hi=3 sum=17
  lo=0 hi=2 sum=13
  lo=0 hi=1 sum=9
pointers: 0 1
best 3 days: 23`;

const PY_TREE = `from collections import deque

class Node:
    def __init__(self, v):
        self.v, self.left, self.right = v, None, None

def insert(root, v):                   # smaller goes left, bigger right
    if root is None:
        return Node(v)
    if v < root.v:
        root.left = insert(root.left, v)
    else:
        root.right = insert(root.right, v)
    return root

def inorder(n):                        # left, node, right
    return inorder(n.left) + [n.v] + inorder(n.right) if n else []

def height(n):
    return 1 + max(height(n.left), height(n.right)) if n else 0

def levels(root):                      # BFS: one level at a time
    out, q = [], deque([root])
    while q:
        out.append([n.v for n in q])
        q = deque(c for n in q for c in (n.left, n.right) if c)
    return out

root = None
for v in [50, 30, 70, 20, 40, 60, 80]:
    root = insert(root, v)
print(inorder(root))
print(height(root), levels(root))

chain = None
for v in [20, 30, 40, 50, 60, 70, 80]:  # already sorted: a bad tree
    chain = insert(chain, v)
print(height(chain))`;
const OUT_TREE = `[20, 30, 40, 50, 60, 70, 80]
3 [[50], [30, 70], [20, 40, 60, 80]]
7`;

// practice solutions (ran with Python 3.13)
const PY_PRACTICE = `# P1: balanced brackets with a stack
def balanced(s):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:
            return False
    return not stack
print("P1", balanced("([]{})"), balanced("([)]"), balanced("(("))

# P2: two-sum, never the same item twice
def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return seen[target - x], i
        seen[x] = i
print("P2", two_sum([3, 2, 4], 6), two_sum([3, 3], 6))

# P3: longest run with no repeated letter (sliding window)
def longest(s):
    last, left, best = {}, 0, 0
    for right, ch in enumerate(s):
        if last.get(ch, -1) >= left:
            left = last[ch] + 1          # jump past the repeat
        last[ch] = right
        best = max(best, right - left + 1)
    return best
print("P3", longest("abcabcbb"), longest("pwwkew"), longest("bbbb"))

# P4: count islands in a grid (BFS)
from collections import deque
def islands(grid):
    rows, cols, seen, count = len(grid), len(grid[0]), set(), 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "1" and (r, c) not in seen:
                count += 1
                q = deque([(r, c)])
                seen.add((r, c))
                while q:
                    y, x = q.popleft()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] == "1" and (ny, nx) not in seen:
                            seen.add((ny, nx))
                            q.append((ny, nx))
    return count
print("P4", islands(["11000", "11000", "00100", "00011"]))

# P5: the k most common words (Counter + heap)
import heapq
from collections import Counter
words = "the cat sat on the mat the cat ran".split()
counts = Counter(words)
print("P5", heapq.nlargest(2, counts.items(), key=lambda kv: kv[1]))`;
const OUT_PRACTICE = `P1 True False False
P2 (1, 2) (0, 1)
P3 3 3 1
P4 3
P5 [('the', 3), ('cat', 2)]`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one file; each step lights up its own block.
const parts: [string, string][] = [
  ['# Big-O: count the steps for three sizes', PY_STEPS],
  ['# arrays: a list is one block of memory', PY_ARRAY],
  ['# linked list: nodes that point to the next one', PY_LINKED],
  ['# stack: last in, first out', PY_STACK],
  ['# queue: first in, first out', PY_QUEUE],
  ['# hash table: the key says which bucket', PY_HASH],
  ['# binary search: halve a sorted list', PY_BSEARCH],
  ['# merge sort: split, sort the halves, merge', PY_MERGE],
  ['# recursion: a function that calls itself', PY_FIB],
  ['# dynamic programming: ways to climb n stairs', PY_STAIRS],
  ['# dynamic programming: edit distance', PY_DP],
  ['# heap: the smallest item is always on top', PY_HEAP],
  ['# patterns: hash map, two pointers, sliding window', PY_TWO],
  ['# trees: a binary search tree, traversal, BFS', PY_TREE],
  ['# picking a structure: list vs set', PY_PICK],
  ['# practice: solutions (each runs on its own)', PY_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- data for the diagrams
const LETTERS = ['a', 'b', 'c', 'd', 'e', 'f'];

const NUMS = [3, 8, 12, 17, 21, 26, 30, 34, 37, 41, 45, 50, 55, 61, 68, 72];
/** lo, mid, hi of each round when searching for 37. */
const ROUNDS: [number, number, number][] = [[0, 7, 15], [8, 11, 15], [8, 9, 10], [8, 8, 8]];
const MIDS = ROUNDS.map((r) => r[1]);

const HASH_WORDS = ['cat', 'dog', 'sun', 'map', 'act', 'pen'];
const codes = (w: string) => [...w].reduce((s, c) => s + c.charCodeAt(0), 0);
const BUCKETS: string[][] = Array.from({ length: 8 }, () => []);
HASH_WORDS.forEach((w, i) => BUCKETS[codes(w) % 8].push(`${w}: ${i + 1}`));

const A = 'kitten', B = 'sitting';
const DP: number[][] = [
  [0, 1, 2, 3, 4, 5, 6, 7], [1, 1, 2, 3, 4, 5, 6, 7], [2, 2, 1, 2, 3, 4, 5, 6], [3, 3, 2, 1, 2, 3, 4, 5],
  [4, 4, 3, 2, 1, 2, 3, 4], [5, 5, 4, 3, 2, 2, 3, 4], [6, 6, 5, 4, 3, 3, 2, 3],
];
/** The cells of one cheapest path from the top-left to the bottom-right. */
const DP_PATH = ['0,0', '1,1', '2,2', '3,3', '4,4', '5,5', '6,6', '6,7'];
const DP_CHANGE = ['1,1', '5,5', '6,7'];

const HEAP: [string, number][] = [['sat', 0.02], ['the', 0.05], ['mat', 0.12], ['cat', 0.41], ['a', 0.18], ['dog', 0.22]];

// The call tree of fib(5): each circle is one call. Green calls are the
// first time that n is seen; rose ones repeat work a memo would skip.
function fibTree(): string {
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  const seen = new Set<number>();
  let leaf = 0, k = 0;
  const walk = (n: number, depth: number, parent?: string): number => {
    const id = `c${k}`;
    k += 1;
    const first = !seen.has(n);
    seen.add(n);
    if (parent) edges.push({ from: parent, to: id, dim: !first });
    let x: number;
    if (n < 2) { x = 26 + leaf * 50; leaf += 1; } else {
      const a = walk(n - 1, depth + 1, id), b = walk(n - 2, depth + 1, id);
      x = (a + b) / 2;
    }
    nodes.push({ id, x, y: 22 + depth * 50, label: String(n), tone: first ? 'keep' : 'null' });
    return x;
  };
  walk(5, 0);
  return graph({ w: 404, h: 244, r: 16, nodes, edges, title: 'the calls of fib(5)',
    caption: 'One circle per call; the number is n. Green: first time. Rose: repeated work.' });
}

function heapTree(): string {
  const pos: [number, number][] = [[150, 22], [80, 92], [220, 92], [40, 162], [120, 162], [196, 162]];
  const nodes: GraphNode[] = HEAP.map(([tok, p], i) => ({ id: String(i), x: pos[i][0], y: pos[i][1], box: 52, label: tok,
    sub: String(p), subRight: i === 1 || i === 2, tone: i === 0 ? 'keep' : '' }));
  const edges: GraphEdge[] = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5]].map(([a, b]) => ({ from: String(a), to: String(b) }));
  return graph({ w: 290, h: 196, nodes, edges, title: 'the heap as a tree' });
}

// The BST built from 50, 30, 70, 20, 40, 60, 80; the path to 60 is lit.
function bstTree(): string {
  const vals = [50, 30, 70, 20, 40, 60, 80];
  const pos: [number, number][] = [[150, 22], [80, 92], [220, 92], [40, 162], [120, 162], [180, 162], [260, 162]];
  const path = new Set([50, 70, 60]);
  const nodes: GraphNode[] = vals.map((v, i) => ({ id: String(i), x: pos[i][0], y: pos[i][1], label: String(v), tone: path.has(v) ? 'keep' : '' }));
  const edges: GraphEdge[] = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6]].map(([a, b]) => ({ from: String(a), to: String(b), dim: !(path.has(vals[a]) && path.has(vals[b])) }));
  return graph({ w: 300, h: 196, r: 16, nodes, edges, title: 'a binary search tree', caption: 'Green: the path to 60. Smaller goes left, bigger goes right.' });
}

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const DSA_QA = [
  card('1. What is Big-O, and what are the common ones?', 'How the work grows as the input grows, ignoring constants. O(1) same at any size, O(log n) one more step per doubling, O(n) grows with n, O(n log n) good sorting, O(n²) every pair. At a million items: 20 steps, a million, about 20 million, a million million (step 1).'),
  card('2. Array (list) versus linked list?', 'An array is one block: item i is O(1), but inserting at the front shifts everything, O(n); 1,283 µs against 0.25 µs at the end (step 2). A linked list adds at the front in O(1) but must walk to item i, O(n) (step 3).'),
  card('3. Stack versus queue?', 'A stack is last in, first out: undo, the call stack, checking brackets (practice 1). A queue is first in, first out: jobs in arrival order, BFS. In Python use a list for a stack and collections.deque for a queue (steps 4 and 5).'),
  card('4. How does a hash table give O(1) lookups?', 'A hash function turns the key into a bucket number, so the lookup jumps straight there (step 6). Two keys in one bucket is a collision, handled by a short list or probing; the table grows when it fills. Worst case O(n), average O(1). Keys must not change, which is why lists cannot be dict keys.'),
  card('5. Solve two-sum in O(n).', 'Walk once with a dict of value → index; for each x ask whether target − x is already in it. [2, 7, 11, 15], 9 → (0, 1) (step 13). Check before you add x, so [3, 2, 4], 6 gives (1, 2), not (0, 0) (practice 2).'),
  card('6. When do you use binary search?', 'On sorted data: halve the range each step, O(log n); 37 in 16 numbers took 4 rounds (step 7). Mention the off-by-one traps: lo ≤ hi, and mid = (lo + hi) // 2. It also finds the first value that passes a yes / no test.'),
  card('7. Which sort, and how fast can sorting be?', 'Comparison sorts cannot beat O(n log n). Merge sort always gets it and is stable but needs extra memory (step 8); quicksort is usually faster in practice but O(n²) on bad pivots. Python’s sorted uses Timsort: O(n log n), stable, fast on nearly sorted data.'),
  card('8. Recursion versus dynamic programming?', 'Recursion solves a problem through smaller copies of itself; plain fib(5) repeats calls (step 9). Dynamic programming stores each small answer once, by memo or by filling a table bottom-up: stairs and edit distance (steps 10 and 11). Clues: overlapping subproblems and “count the ways” or “minimum cost”.'),
  card('9. BFS versus DFS, and what is a BST?', 'BFS uses a queue and goes level by level, so it finds the fewest hops; DFS goes deep first with a stack or recursion (step 14). A binary search tree keeps smaller left and bigger right: O(log n) when balanced, but sorted inserts make a chain of height 7 (step 14). Islands in a grid is a BFS question (practice 4).'),
  card('10. How do you get the top k of n items?', 'Use a heap of size k: O(n log k), not a full sort, O(n log n) (step 12). heapq.nlargest(2, …) gave the and cat (practice 5). Same idea as top-k sampling in a language model.'),
];

const DSA_PRACTICE = [
  card('1. Balanced brackets', 'Write balanced(s) with a stack. Check "([]{})", "([)]" and "((". Why must the stack be empty at the end?'),
  card('2. Two-sum, safely', 'Return the indexes of two different items that add up to the target. Test [3, 2, 4] with 6 and [3, 3] with 6. Why check the dict before adding x?'),
  card('3. Longest run with no repeat', 'Find the length of the longest stretch with no repeated letter in "abcabcbb", "pwwkew" and "bbbb", in one pass with a sliding window.'),
  card('4. Count islands', 'In the grid 11000 / 11000 / 00100 / 00011, a 1 is land. Count the islands (land joined up, down, left or right) with BFS.'),
  card('5. Top k words', 'In "the cat sat on the mat the cat ran", find the 2 most common words with Counter and a heap.'),
  card('6. Say it out loud', 'Explain to a junior developer how you would turn an O(n²) “check every pair” answer into O(n), with two-sum as the example.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-data-structures-algorithms',
  code,
  factsTitle: 'Costs',
  factsFoot: 'O(1): the same work at any size. O(n): work grows with the size. O(log n): one more step each time the size doubles.',
  steps: [
  {
    label: 'Big-O',
    title: 'Big-O in plain words: how the work grows',
    kind: 'Concept',
    body: [
      'Every step in this lesson says how fast something is with a short label like <strong>O(1)</strong> or <strong>O(n)</strong>. This is <strong>Big-O</strong>: it does not say “2 seconds”, it says how the work <em>grows</em> when the data gets bigger. <strong>n</strong> is the number of items: 8 words, 1,000 rows, a million tokens.',
      'You will meet six of them, from best to worst. <strong>O(1)</strong> (constant): the same work at any size. <strong>O(log n)</strong> (logarithmic): one more step each time n doubles. <strong>O(n)</strong> (linear): one look at each item. <strong>O(n log n)</strong>: about log n rounds over all n items, the cost of good sorting. <strong>O(n²)</strong> (quadratic): every item with every other item. <strong>O(2ⁿ)</strong> (exponential): the work doubles with each extra item.',
      'The code counts the steps. With a million items, log n is only 20 steps, n log n about 20 million, and n² a million million. 2ⁿ is far worse: at n = 1,000 it is already a number with 302 digits, so the chart cuts it off.',
    ],
    plain: [
      { term: 'Big-O', means: 'A label for how fast the work grows as the input grows.', everyday: '“Twice the guests, twice the dishes” is O(n); “same kettle, any guests” is O(1).', ai: 'It tells you if a model or a data step will still finish when the data is 1,000 × bigger.' },
      { term: 'n', means: 'The size of the input: how many items there are.', everyday: 'The number of pages in a book, or people in a room.', ai: 'The number of tokens in a prompt, rows in a dataset, or words in a vocabulary.' },
    ],
    example: { title: 'n grows from 1,000 to 1,000,000', steps: [
      'O(1): still 1 step. O(log n): 10 → 20 steps.',
      'O(n): 1,000 → 1,000,000 steps, 1,000 × more.',
      'O(n²): 1 million → 1 million million, 1,000,000 × more.',
    ] },
    note: { title: 'Rule of thumb', text: 'O(1), O(log n), O(n) and O(n log n) are fine for millions of items. O(n²) is fine up to tens of thousands. O(2ⁿ) is hopeless past about 40.' },
    lines: block(0),
    facts: [
      { label: 'n', value: '1,000,000' },
      { label: 'log n', value: '20', hint: 'O(log n)', hot: true },
      { label: 'n log n', value: '19,931,569' },
      { label: 'n²', value: '10¹²', hint: 'O(n²)' },
    ],
    view: () => row(
      table({ title: 'the six you will meet', sub: 'best at the top', cols: ['Big-O', 'in plain words', 'everyday', 'in AI'], wave: true,
        rows: [
          ['O(1)', 'same work at any size', 'open a book at a bookmark', 'look up a token’s vector'],
          ['O(log n)', '+1 step when n doubles', 'halve a dictionary to a word', 'find a word in a sorted vocab'],
          ['O(n)', 'one look at each item', 'read every page', 'one pass over the data'],
          ['O(n log n)', 'log n rounds over n items', 'sort cards by merging piles', 'sort scores to rank results'],
          ['O(n²)', 'every item vs every item', 'all in a room shake hands', 'attention: token vs token'],
          ['O(2ⁿ)', 'doubles per extra item', 'every on/off mix of n switches', 'try every subset of features'],
        ],
        cellTone: (i, j) => (j !== 0 ? '' : i < 2 ? 'keep' : i < 4 ? 'b' : i === 4 ? 'a' : 'null') }),
    ) + row(
      plane({ x: [0, 16], y: [0, 40], unit: 17, unitY: 5.6, step: 4, stepY: 10, padL: 30, title: 'steps for n items',
        paths: [
          { pts: fn(() => 1, 0, 12), tone: 'b' },
          { pts: fn((x) => Math.log2(Math.max(x, 1)), 1, 12), tone: 'keep', dash: true },
          { pts: fn((x) => x, 0, 12), tone: 'keep' },
          { pts: fn((x) => x * Math.log2(x), 1, 11.39), tone: 'hot' },
          { pts: fn((x) => x * x, 0, Math.sqrt(40)), tone: 'a' },
          { pts: fn((x) => 2 ** x, 0, Math.log2(40)), tone: 'null' },
        ],
        points: [
          { at: [12, 1], label: 'O(1)', tone: 'b', lift: 4 },
          { at: [12, Math.log2(12)], label: 'O(log n)', tone: 'keep', lift: 5 },
          { at: [12, 12], label: 'O(n)', tone: 'keep' },
          { at: [11.39, 11.39 * Math.log2(11.39)], label: 'O(n log n)', tone: 'hot' },
          { at: [Math.sqrt(40), 40], label: 'O(n²)', tone: 'a' },
          { at: [Math.log2(40), 40], label: 'O(2ⁿ)', tone: 'null', side: 'left' },
        ] }),
      codeBox(PY_STEPS, 'python', 'steps.py'),
      output(OUT_STEPS, { title: 'Output: steps', tone: (i) => (i >= 8 ? (i === 11 ? 'null' : i === 9 ? 'keep' : '') : '') }),
    ),
  },
  {
    label: 'Arrays',
    title: 'Arrays: one block of memory',
    kind: 'Concept',
    body: [
      'A Python list is an <strong>array</strong>: its items sit side by side in one block of memory, like numbered boxes. To find item i the computer jumps straight to <em>start + i × size</em>, so <code>a[0]</code> and <code>a[500_000]</code> take the same time. That is <strong>O(1)</strong>: the same work at any size.',
      'Adding at the <strong>end</strong> is also O(1): write into the next free box. Adding at the <strong>front</strong> is not. Every item must move one box to the right to make room (amber in the diagram), so the work grows with the length: <strong>O(n)</strong>.',
      'The output shows the gap on a list of a million numbers: <code>append</code> took 0.25 µs, <code>insert(0, …)</code> about 1,300 µs, some 5,000 times slower.',
    ],
    plain: [
      { term: 'array', means: 'A row of boxes side by side in memory, each with a number.', everyday: 'A row of numbered lockers: go straight to locker 42.', ai: 'NumPy arrays and tensors that hold a model’s numbers.' },
      { term: 'index', means: 'The box number of an item; Python starts counting at 0.', everyday: 'A house number on a street.', ai: 'Token ids are indexes into the vocabulary and the embedding table.' },
      { term: 'memory', means: 'Where the computer keeps data while a program runs.', everyday: 'A desk you work on, not the filing cabinet (the disk).', ai: 'A GPU’s memory decides how big a model and batch can be.' },
    ],
    example: { title: 'Insert z at the front of 6 items', steps: [
      'f moves to box 6, e to box 5, … a to box 1: <strong>6 moves</strong>.',
      'Then z goes into box 0.',
      'With a million items: a million moves, for one insert.',
    ] },
    note: { title: 'In AI', text: 'NumPy arrays and PyTorch tensors are blocks like this, which is why they are fast to index and why you should build a list with append and convert it once, not insert at the front.' },
    lines: block(1),
    facts: [
      { label: 'a[i]', value: 'O(1)', hot: true },
      { label: 'append', value: 'O(1)', hint: '0.25 µs' },
      { label: 'insert(0, x)', value: 'O(n)', hint: '1,283 µs' },
      { label: 'Items moved', value: 'n' },
    ],
    view: () => row(
      col(
        cells({ title: 'before', sub: 'list of 6', items: LETTERS }),
        cells({ title: 'after insert(0, "z")', sub: 'every item moved one box', items: ['z', ...LETTERS],
          tone: (i) => (i === 0 ? 'hot' : 'a') }),
        cells({ title: 'after append("z")', sub: 'nothing moved', items: [...LETTERS, 'z'],
          tone: (i) => (i === 6 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_ARRAY, 'python', 'array.py'),
        output(OUT_ARRAY, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Linked list',
    title: 'Linked lists: each item points to the next',
    kind: 'Concept',
    body: [
      'A <strong>linked list</strong> stores each item in its own small <em>node</em>, anywhere in memory. Each node holds a value and a pointer to the next node; the last one points to <code>None</code>. You only keep the first node, the <strong>head</strong>.',
      'Adding at the front is <strong>O(1)</strong>: make a new node that points to the old head, and call it the head. Nothing moves.',
      'The price: there are no box numbers to jump to. To reach “mat” you start at the head and follow 3 pointers. Reaching item i takes i hops: <strong>O(n)</strong>. Arrays and linked lists trade the same two costs in opposite directions.',
    ],
    plain: [
      { term: 'node', means: 'One small box that holds a value and a link to the next box.', everyday: 'One clue in a treasure hunt.', ai: 'A node in a graph or a tree, like one step in a model’s graph.' },
      { term: 'pointer', means: 'A stored address that says where the next item is.', everyday: 'The “go to the oak tree” on a clue card.', ai: 'Python names and references point at objects the same way.' },
      { term: 'head', means: 'The first node; the list is reached through it.', everyday: 'The first clue that starts the hunt.', ai: 'Same idea as the root of a tree: every search starts there.' },
    ],
    example: { title: 'Add “the” at the front', steps: [
      'Make node “the” whose next is the old head, “cat”.',
      'Set head = the new node. <strong>1 step</strong>, whatever the length.',
      'Walk to “mat”: the → cat → sat → mat, <strong>3 hops</strong>, as printed.',
    ] },
    note: { title: 'In Python', text: 'You rarely write a linked list yourself. collections.deque (next steps) is built from linked blocks, so it gets fast adds and removes at both ends.' },
    lines: block(2),
    facts: [
      { label: 'Add at front', value: 'O(1)', hot: true },
      { label: 'Reach item i', value: 'O(n)', hint: 'i hops' },
      { label: 'Hops to “mat”', value: '3' },
      { label: 'Last node → ', value: 'None' },
    ],
    view: () => row(
      col(
        graph({ w: 410, h: 120, title: 'nodes and pointers',
          nodes: [
            { id: 'head', x: 34, y: 34, box: 56, label: 'head', tone: 'b' },
            { id: 'the', x: 112, y: 84, box: 54, label: 'the', tone: 'hot', sub: 'new' },
            { id: 'cat', x: 194, y: 84, box: 54, label: 'cat' },
            { id: 'sat', x: 276, y: 84, box: 54, label: 'sat' },
            { id: 'mat', x: 358, y: 84, box: 54, label: 'mat', tone: 'keep' },
            { id: 'none', x: 358, y: 22, box: 54, label: 'None', dim: true },
          ],
          edges: [
            { from: 'head', to: 'the', dir: true, tone: 'hot' }, { from: 'the', to: 'cat', dir: true, tone: 'hot' },
            { from: 'cat', to: 'sat', dir: true }, { from: 'sat', to: 'mat', dir: true }, { from: 'mat', to: 'none', dir: true, dash: true },
          ] }),
        table({ title: 'array vs linked list', cols: ['operation', 'array (list)', 'linked list'], wave: true,
          rows: [['get item i', 'O(1) jump', 'O(n) walk'], ['add at front', 'O(n) shift', 'O(1) relink'], ['add at end', 'O(1)', 'O(1) with a tail']],
          cellTone: (i, j) => (j === 0 ? '' : [['keep', 'null'], ['null', 'keep'], ['keep', 'keep']][i][j - 1] as 'keep' | 'null') }),
      ),
      col(
        codeBox(PY_LINKED, 'python', 'linked.py'),
        output(OUT_LINKED, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Stack',
    title: 'Stacks: last in, first out',
    kind: 'Concept',
    body: [
      'A <strong>stack</strong> is a pile: you <em>push</em> onto the top and <em>pop</em> from the top, so the last thing in is the first thing out. A Python list is a fine stack: <code>append</code> pushes and <code>pop()</code> pops, both O(1) at the end.',
      'Classic use: checking brackets. Push every opening bracket. On a closing bracket, pop the top; it must be the matching opener. At the end the stack must be empty.',
      'In <code>{[()]}</code> the stack grows to 3, then shrinks back to empty: balanced. In <code>([)]</code> the <code>)</code> pops <code>[</code>, which does not match: not balanced.',
    ],
    plain: [
      { term: 'stack (LIFO)', means: 'Last in, first out: you only add and take at the top.', everyday: 'A pile of plates: take the one you put down last.', ai: 'Undo in an editor, and the call stack behind every traceback.' },
      { term: 'push / pop', means: 'Push puts an item on top; pop takes the top item off.', everyday: 'Put a plate on the pile; take the top plate.', ai: 'append() and pop() on a Python list.' },
    ],
    example: { title: 'Why ([)] fails', steps: [
      'Push ( → [(]. Push [ → [(, []. ',
      'Read ). Pop the top: <strong>[</strong>. It should be (.',
      'Mismatch → return <strong>False</strong>. The ] is never read.',
    ] },
    note: { title: 'You use one daily', text: 'Python keeps a call stack: each function call is pushed, and popped when it returns. A traceback is that stack printed out, and “maximum recursion depth exceeded” means it got too tall.' },
    lines: block(3),
    facts: [
      { label: 'push', value: 'O(1)', hint: 'append' },
      { label: 'pop', value: 'O(1)', hint: 'pop()' },
      { label: 'Deepest', value: '3' },
      { label: '([)]', value: 'False', hot: true },
    ],
    view: () => row(
      col(
        graph({ w: 150, h: 150, title: 'stack at its tallest',
          nodes: [
            { id: 'top', x: 40, y: 28, box: 60, label: '(', tone: 'hot' },
            { id: 'mid', x: 40, y: 72, box: 60, label: '[' },
            { id: 'bot', x: 40, y: 116, box: 60, label: '{' },
            { id: 'tl', x: 112, y: 28, box: 56, label: 'top', tone: 'b' },
          ],
          edges: [{ from: 'tl', to: 'top', dir: true, tone: 'hot' }] }),
        table({ title: 'trace: {[()]}', cols: ['read', 'action', 'stack'], wave: true,
        rows: [['{', 'push', '{'], ['[', 'push', '{ ['], ['(', 'push', '{ [ ('], [')', 'pop ( ✓', '{ ['], [']', 'pop [ ✓', '{'], ['}', 'pop { ✓', 'empty']],
        cellTone: (i, j) => (j === 1 ? (i < 3 ? 'b' : 'keep') : ''),
        caption: 'Empty at the end → balanced.' }),
      ),
      codeBox(PY_STACK, 'python', 'stack.py'),
      output(OUT_STACK, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 9 ? 'null' : '') }),
    ),
  },
  {
    label: 'Queue',
    title: 'Queues: first in, first out',
    kind: 'Concept',
    body: [
      'A <strong>queue</strong> is a line: items join at the <em>back</em> and leave from the <em>front</em>, so the first in is the first out. You met one in Discrete Maths: breadth-first search runs on a queue.',
      'A list makes a poor queue. <code>pop(0)</code> removes the front, and then every other item shifts left one box: O(n), like inserting at the front.',
      '<code>collections.deque</code> (“deck”, double-ended queue) adds and removes at <strong>both ends in O(1)</strong>. On 100,000 items, <code>list.pop(0)</code> took 29 µs and <code>deque.popleft()</code> 0.056 µs, about 500 times faster.',
    ],
    plain: [
      { term: 'queue (FIFO)', means: 'First in, first out: join at the back, leave from the front.', everyday: 'The line at a coffee shop.', ai: 'Requests waiting for a model server; batches waiting for the GPU.' },
      { term: 'deque', means: 'A double-ended queue: fast adds and removes at both ends.', everyday: 'A line where people can also join or leave at the front.', ai: 'A fixed-size history of recent rewards or messages.' },
    ],
    example: { title: 'Serve requests in order', steps: [
      'Queue: req1, req2. req3 arrives → <code>append</code> → req1, req2, req3.',
      '<code>popleft()</code> → <strong>req1</strong> is served first: it waited longest.',
      'Left in line: req2, req3.',
    ] },
    note: { title: 'In AI', text: 'A model server keeps incoming requests in a queue and takes them from the front in batches. A data loader keeps a queue of ready batches so the GPU never waits.' },
    lines: block(4),
    facts: [
      { label: 'append', value: 'O(1)' },
      { label: 'popleft', value: 'O(1)', hot: true },
      { label: 'list.pop(0)', value: 'O(n)', hint: '29 µs' },
      { label: 'Speed-up', value: '≈ 500×' },
    ],
    view: () => row(
      col(
        cells({ title: 'deque', sub: 'front on the left', items: ['req1', 'req2', 'req3'], tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : ''),
          caption: 'popleft() takes req1 · append() added req3' }),
        cells({ title: 'after popleft()', items: ['req2', 'req3'] }),
        table({ title: 'remove the front, 100,000 items', cols: ['how', 'time each', 'cost'], wave: true,
          rows: [['list.pop(0)', '28.944 µs', 'O(n): all shift left'], ['deque.popleft()', '0.056 µs', 'O(1): nothing moves']],
          rowTone: (i) => (i === 1 ? 'keep' : ''), cellTone: (i, j) => (i === 0 && j === 1 ? 'null' : '') }),
      ),
      col(
        codeBox(PY_QUEUE, 'python', 'queue.py'),
        output(OUT_QUEUE, { title: 'Output', tone: (i) => (i === 1 ? 'null' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Hash table',
    title: 'Hash tables: the key tells you where to look',
    kind: 'Concept',
    body: [
      'A Python <code>dict</code> or <code>set</code> is a <strong>hash table</strong>: an array of <em>buckets</em>. A <strong>hash function</strong> turns the key into a number, and that number mod the array size picks the bucket.',
      'Our toy hash adds up the letter codes: “dog” = 100 + 111 + 103 = 314, and 314 mod 8 = <strong>2</strong>, so dog goes in bucket 2. To look dog up later, hash again and look in bucket 2 only: <strong>O(1)</strong>, however many keys there are.',
      'Two keys can land in the same bucket, a <strong>collision</strong>: cat and act have the same letters, so the same sum. Then you check the few keys in that bucket. Python’s real hash mixes the bits much better, and it grows the array before buckets get crowded.',
    ],
    plain: [
      { term: 'hash function', means: 'Turns a key into a number that says which bucket to use.', everyday: 'A cloakroom ticket number for your coat.', ai: 'Feature hashing turns words into column numbers.' },
      { term: 'bucket', means: 'One slot of the table; it holds the keys that hash to it.', everyday: 'One numbered hook in the cloakroom.', ai: 'Vector databases group similar vectors into buckets too.' },
      { term: 'collision', means: 'Two different keys land in the same bucket.', everyday: 'Two coats on the same hook; check the tags.', ai: 'Two words sharing a hashed feature column.' },
    ],
    example: { title: 'Look up “act”', steps: [
      'a + c + t = 97 + 99 + 116 = 312. 312 mod 8 = <strong>0</strong>.',
      'Bucket 0 holds cat and act. Compare: cat ≠ act, act = act ✓.',
      '2 comparisons, not 6. With a million keys it is still about 1 or 2.',
    ] },
    note: { title: 'Keys must not change', text: 'The bucket comes from the key, so keys must be hashable and fixed: strings, numbers and tuples work; lists do not (a changed list would sit in the wrong bucket).' },
    lines: block(5),
    facts: [
      { label: 'Buckets', value: '8' },
      { label: 'dog → bucket', value: '2', hint: '314 mod 8' },
      { label: 'Collisions', value: '2 buckets' },
      { label: 'Lookup', value: 'O(1)', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'hash the keys', cols: ['key', 'letter codes', 'sum', 'mod 8'], wave: true,
          rows: HASH_WORDS.map((w) => [w, [...w].map((c) => c.charCodeAt(0)).join(' + '), codes(w), codes(w) % 8]),
          rowTone: (i) => (HASH_WORDS[i] === 'dog' ? 'b' : HASH_WORDS[i] === 'act' ? 'a' : ''),
          colTone: (j) => (j === 3 ? 'hot' : '') }),
        callout('cat and act sum to 312 → both in bucket 0: a collision.', 'a'),
      ),
      table({ title: 'the table', sub: '8 buckets', cols: ['bucket', 'entries'], wave: true,
        rows: BUCKETS.map((b, i) => [i, b.length ? b.join(', ') : '—']),
        cellTone: (i, j) => (j === 1 && BUCKETS[i].length > 1 ? 'a' : j === 1 && i === 2 ? 'b' : j === 1 && !BUCKETS[i].length ? 'drop' : '') }),
    ) + row(
      codeBox(PY_HASH, 'python', 'hash.py'),
      output(OUT_HASH, { title: 'Output', tone: (i) => (i === 1 ? 'a' : '') }),
    ),
  },
  {
    label: 'Binary search',
    title: 'Binary search: halve the list each time',
    kind: 'Step',
    body: [
      'To find a number in a <strong>sorted</strong> list, look at the middle. If it is too small, the target can only be in the right half; if too big, the left half. Throw the other half away and repeat.',
      'Searching for 37 in 16 numbers: the middle (index 7) is 34, too small → keep 8–15. Middle 50, too big → keep 8–10. Middle 41, too big → keep 8. Index 8 is <strong>37</strong>: found in 4 looks.',
      'Each look halves what is left, so n items need about <strong>log₂ n</strong> looks: 16 → 4, a million → 20, a billion → 30. Python’s <code>bisect</code> module does this for you.',
    ],
    plain: [
      { term: 'sorted', means: 'In order, smallest to largest (or A to Z).', everyday: 'A dictionary: words in alphabetical order.', ai: 'Sorted lists of scores, ids or timestamps can be searched by halving.' },
      { term: 'log₂ n', means: 'How many times you can halve n before 1 is left.', everyday: '16 → 8 → 4 → 2 → 1 is 4 halvings, so log₂ 16 = 4.', ai: 'Why a tree of 1,000,000 items is only about 20 levels deep.' },
    ],
    example: { title: 'Round 2, by hand', steps: [
      'lo = 8, hi = 15 → mid = (8 + 15) // 2 = <strong>11</strong>.',
      'nums[11] = 50 > 37 → the answer is left of 11.',
      'hi = 11 − 1 = <strong>10</strong>. Now only 8, 9, 10 are left.',
    ] },
    note: { title: 'Only when sorted', text: 'If the list is not sorted, throwing half away can throw the answer away. Sorting once (next step) and then searching many times is a common trade.' },
    lines: block(6),
    facts: [
      { label: 'Items', value: '16' },
      { label: 'Looks', value: '4', hint: 'log₂ 16', hot: true },
      { label: '1 million items', value: '20 looks' },
      { label: 'Cost', value: 'O(log n)' },
    ],
    view: () => row(
      col(
        cells({ title: 'nums', sub: 'sorted · 16 items · target 37', small: true, items: NUMS,
          tone: (i) => (i === 8 ? 'keep' : MIDS.includes(i) ? 'hot' : i < 8 || i > 10 ? 'drop' : '') }),
        callout('Blue: the middles looked at. Faded: thrown away. Green: found at index 8.'),
      ),
      table({ title: 'trace', cols: ['lo', 'mid', 'hi', 'value', 'next'], wave: true,
        rows: [[0, 7, 15, 34, '< 37 → right'], [8, 11, 15, 50, '> 37 → left'], [8, 9, 10, 41, '> 37 → left'], [8, 8, 8, 37, 'found ✓']],
        rowTone: (i) => (i === 3 ? 'keep' : ''), colTone: (j) => (j === 1 ? 'hot' : '') }),
    ) + row(
      codeBox(PY_BSEARCH, 'python', 'binary_search.py'),
      output(OUT_BSEARCH, { title: 'Output: lo mid hi nums[mid]', tone: (i) => (i === 3 ? 'keep' : '') }),
    ),
  },
  {
    label: 'Merge sort',
    title: 'Merge sort: split, then merge in order',
    kind: 'Step',
    body: [
      '<strong>Merge sort</strong> splits the list in half again and again until every piece has one item (one item is already sorted). Then it <em>merges</em> pieces back in pairs.',
      'Merging two sorted lists is easy: compare their first items, take the smaller, repeat. [3, 27, 38, 43] and [5, 9, 10, 82] → take 3, then 5, 9, 10, then 27, 38, 43, then 82.',
      'There are <strong>log₂ n</strong> levels of merging (8 items: 3 levels) and each level touches all n items once, so the cost is <strong>O(n log n)</strong>. That is close to O(n), and far better than the O(n²) of comparing every pair.',
    ],
    plain: [
      { term: 'merge', means: 'Join two sorted lists into one sorted list.', everyday: 'Two sorted piles of exam papers turned into one pile.', ai: 'Merging sorted results from many machines or shards.' },
      { term: 'O(n log n)', means: 'n items handled in each of about log n rounds.', everyday: '8 cards, 3 rounds of merging, each round touches all 8.', ai: 'The cost of sorting predictions to rank or pick a threshold.' },
    ],
    example: { title: 'Merge [27, 38] and [3, 43]', steps: [
      '27 vs 3 → take <strong>3</strong>. 27 vs 43 → take <strong>27</strong>.',
      '38 vs 43 → take <strong>38</strong>. Left is empty → add the rest: <strong>43</strong>.',
      'Result [3, 27, 38, 43], line 3 of the output.',
    ] },
    note: { title: 'In Python', text: 'sorted() and list.sort() use Timsort, a merge sort tuned to spot runs that are already in order. It is O(n log n) and stable: equal items keep their order.' },
    lines: block(7),
    facts: [
      { label: 'Items', value: '8' },
      { label: 'Merge levels', value: '3', hint: 'log₂ 8' },
      { label: 'Cost', value: 'O(n log n)', hot: true },
      { label: 'Python', value: 'Timsort' },
    ],
    view: () => row(
      col(
        cells({ title: 'level 0', sub: '8 pieces of 1', items: [38, 27, 43, 3, 9, 82, 10, 5], index: false, gapAfter: [0, 1, 2, 3, 4, 5, 6] }),
        cells({ title: 'level 1', sub: 'merge pairs', items: [27, 38, 3, 43, 9, 82, 5, 10], index: false, gapAfter: [1, 3, 5], tone: () => 'b' }),
        cells({ title: 'level 2', sub: 'merge pairs of pairs', items: [3, 27, 38, 43, 5, 9, 10, 82], index: false, gapAfter: [3], tone: () => 'a' }),
        cells({ title: 'level 3', sub: 'sorted', items: [3, 5, 9, 10, 27, 38, 43, 82], index: false, tone: () => 'keep' }),
        output(OUT_MERGE, { title: 'Output', tone: (i) => (i === 2 || i === 5 ? 'a' : i === 6 ? 'keep' : '') }),
      ),
      codeBox(PY_MERGE, 'python', 'merge_sort.py'),
    ),
  },
  {
    label: 'Recursion',
    title: 'Recursion: a function that calls itself',
    kind: 'Concept',
    body: [
      'A <strong>recursive</strong> function solves a problem by calling itself on smaller versions of it, until it reaches a <em>base case</em> small enough to answer directly. Merge sort was one. Fibonacci is another: fib(n) = fib(n − 1) + fib(n − 2), and fib(0) = 0, fib(1) = 1.',
      'The tree shows every call made by fib(5): <strong>15</strong>. Many are repeats (rose): fib(2) is worked out 3 times, fib(3) twice. The repeats snowball: fib(25) makes <strong>242,785</strong> calls.',
      'The fix is <strong>memoization</strong>: remember each answer the first time. <code>@lru_cache</code> does it in one line. Then each n is computed once, only the green calls: fib(25) needs 26 calls instead of 242,785.',
    ],
    plain: [
      { term: 'recursion', means: 'A function that solves a problem by calling itself on a smaller part.', everyday: 'Russian dolls: open one, find a smaller one inside.', ai: 'Walking a decision tree or a parse tree, branch by branch.' },
      { term: 'base case', means: 'The smallest case, answered directly, where the calls stop.', everyday: 'The last, solid doll that does not open.', ai: 'A tree stops splitting at a leaf.' },
      { term: 'memoization', means: 'Save each answer the first time; reuse it next time.', everyday: 'Writing a sum on a sticky note instead of adding it again.', ai: 'Caching repeated results, like the key/value cache in LLMs.' },
    ],
    example: { title: 'Count the calls of fib(3)', steps: [
      'fib(3) calls fib(2) and fib(1).',
      'fib(2) calls fib(1) and fib(0). fib(1) and fib(0) are base cases.',
      'Total: fib(3), fib(2), fib(1), fib(0), fib(1) = <strong>5 calls</strong>, one of them a repeat.',
    ] },
    note: { title: 'Base case first', text: 'Without a base case the calls never stop, and Python raises RecursionError after about 1,000 levels of the call stack.' },
    lines: block(8),
    facts: [
      { label: 'fib(5) calls', value: '15' },
      { label: 'fib(25) calls', value: '242,785' },
      { label: 'With memo', value: '26', hot: true },
      { label: 'Plain cost', value: '≈ O(1.6ⁿ)' },
    ],
    view: () => row(
      col(
        fibTree(),
        table({ title: 'number of calls', cols: ['n', 'plain', 'with @lru_cache'], wave: true,
          rows: [[5, 15, 6], [25, '242,785', 26]], colTone: (j) => (j === 2 ? 'keep' : j === 1 ? 'null' : '') }),
      ),
      col(
        codeBox(PY_FIB, 'python', 'fib.py'),
        output(OUT_FIB, { title: 'Output: value, calls', tone: (i) => (i === 1 ? 'null' : i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'DP: stairs',
    title: 'Dynamic programming: save small answers in a table',
    kind: 'Concept',
    body: [
      '<strong>Dynamic programming</strong> (DP) is for a big problem made of smaller problems that repeat. Solve each small one once, write its answer in a table, and build the big answer from the table.',
      'Example: how many ways can you climb n stairs if each move is 1 or 2 stairs? Your last move onto stair i came from stair i − 1 (a 1-step) or from stair i − 2 (a 2-step). So <strong>ways[i] = ways[i − 1] + ways[i − 2]</strong>. We know ways[0] = 1 (stand still) and ways[1] = 1; then fill the boxes from left to right.',
      'This is the memoized fib from the last step, written as a table: the same numbers, each worked out once. 8 stairs: <strong>34</strong> ways, after 7 additions. 50 stairs: 20,365,011,074 ways, still only 49 additions.',
    ],
    plain: [
      { term: 'dynamic programming', means: 'Solve each small problem once, keep the answers in a table, build the big answer from them.', everyday: 'Planning a road trip town by town, writing down the best time to each town.', ai: 'Reinforcement learning builds the value of a state from the values of the next states.' },
      { term: 'sub-problem', means: 'A smaller version of the same problem.', everyday: '“Ways to reach stair 7” is a smaller version of “ways to reach stair 8”.', ai: 'Speech models line up sound and text one short piece at a time.' },
      { term: 'memoization', means: 'Save an answer the first time; look it up after that.', everyday: 'A sticky note with a sum, so you never add it twice.', ai: 'Caching repeated work, like reusing earlier tokens’ results while an LLM writes.' },
    ],
    example: { title: '4 stairs, by hand', steps: [
      'ways[2] = ways[1] + ways[0] = 1 + 1 = <strong>2</strong> (1+1, or 2).',
      'ways[3] = 2 + 1 = <strong>3</strong>. ways[4] = 3 + 2 = <strong>5</strong>.',
      'Check: 1+1+1+1, 1+1+2, 1+2+1, 2+1+1, 2+2. Five ways ✓.',
    ] },
    note: { title: 'Two ways to do DP', text: 'Top-down: write the recursion and add a memo (@lru_cache, last step). Bottom-up: fill the table from the smallest case, as here. Same answers; bottom-up has no deep call stack.' },
    lines: block(9),
    facts: [
      { label: 'Rule', value: 'w[i−1] + w[i−2]' },
      { label: 'ways[8]', value: '34', hot: true },
      { label: 'Additions', value: '7', hint: 'one per box' },
      { label: 'Cost', value: 'O(n)' },
    ],
    view: () => row(
      col(
        cells({ title: 'ways[i]', sub: 'ways to reach stair i', items: [1, 1, 2, 3, 5, 8, 13, 21, 34],
          tone: (i) => (i === 8 ? 'keep' : i === 6 || i === 7 ? 'a' : i < 2 ? 'b' : '') }),
        callout('ways[8] = ways[7] + ways[6] = 21 + 13 = <strong>34</strong>'),
        table({ title: 'fill left to right', sub: 'each box once', cols: ['i', 'ways[i − 1] + ways[i − 2]', 'ways[i]'], wave: true,
          rows: [[2, '1 + 1', 2], [3, '2 + 1', 3], [4, '3 + 2', 5], [5, '5 + 3', 8], [6, '8 + 5', 13], [7, '13 + 8', 21], [8, '21 + 13', 34]],
          rowTone: (i) => (i === 6 ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_STAIRS, 'python', 'stairs.py'),
        output(OUT_STAIRS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'DP: edit distance',
    title: 'Dynamic programming in 2D: edit distance',
    kind: 'Step',
    body: [
      'Same recipe, now with a grid. <strong>Edit distance</strong> is the fewest one-letter changes that turn one word into another. A change is: insert a letter, delete a letter, or replace one letter with another.',
      'The small problems: cell [i][j] holds the distance between the first i letters of “kitten” and the first j letters of “sitting”. Row 0 and column 0 are easy: from an empty word you need j inserts, and to reach an empty word i deletes.',
      'Every other cell looks at three cells that are already filled and keeps the cheapest: the cell above + 1 (delete), the cell to the left + 1 (insert), or the cell up-left + 0 if the two letters match, + 1 if not (replace). The bottom-right cell is the full answer: <strong>3</strong>. The green path shows them: k → s, e → i, and insert g.',
    ],
    plain: [
      { term: 'edit distance', means: 'The fewest one-letter changes that turn one word into another.', everyday: 'How many typos stand between what you typed and the real word.', ai: 'Word error rate for speech models is edit distance over words.' },
      { term: 'D[i][j]', means: 'The table cell for the first i letters of one word and the first j of the other.', everyday: 'A seat in a cinema: row i, seat j.', ai: 'The same row-and-column grid as a matrix.' },
    ],
    example: { title: 'Cell [1][1]: “k” vs “s”', steps: [
      'Above: D[0][1] + 1 = 2. Left: D[1][0] + 1 = 2.',
      'Diagonal: D[0][0] + 1 (k ≠ s) = <strong>1</strong>.',
      'Smallest is 1 → D[1][1] = 1: one replace.',
    ] },
    note: { title: 'In AI', text: 'Speech recognition is scored with word error rate, which is edit distance over words. Spell checkers use it to suggest the nearest real word.' },
    lines: block(10),
    facts: [
      { label: 'Table', value: '7 × 8' },
      { label: 'Cells filled', value: '56', hint: 'each once' },
      { label: 'Distance', value: '3', hot: true },
      { label: 'Cost', value: 'O(n·m)' },
    ],
    view: () => row(
      col(table({ title: 'D[i][j]', sub: 'kitten ↓ · sitting →', cols: ['""', ...B], lead: (i) => (i === 0 ? '""' : A[i - 1]), wave: true,
        rows: DP,
        cellTone: (i, j) => (i === 6 && j === 7 ? 'hot' : DP_CHANGE.includes(`${i},${j}`) ? 'a' : DP_PATH.includes(`${i},${j}`) ? 'keep' : ''),
        caption: 'Green: letters match (free). Amber: a change (+1).' }),
        output(OUT_DP, { title: 'Output', tone: (i) => (i === 7 ? 'keep' : '') }),
      ),
      codeBox(PY_DP, 'python', 'edit_distance.py'),
    ),
  },
  {
    label: 'Heap',
    title: 'Heaps: the smallest is always on top',
    kind: 'Concept',
    body: [
      'A <strong>heap</strong> is a tree where every parent is smaller than its children, so the smallest item is always at the root. It is stored in a plain list: the children of index i sit at <strong>2i + 1</strong> and <strong>2i + 2</strong>.',
      'Pushing adds the item at the end and swaps it up past bigger parents; popping takes the root and lets the last item sink back down. Each walks one branch of the tree, so both are <strong>O(log n)</strong>. Python’s <code>heapq</code> works on a normal list.',
      'The list is <em>not</em> sorted (0.41 comes before 0.18), it only promises the top. That is enough for a <strong>priority queue</strong> and for picking the top k items without sorting everything.',
    ],
    plain: [
      { term: 'heap', means: 'A tree where every parent is smaller than its children.', everyday: 'A to-do pile where the most urgent card is always kept on top.', ai: 'Keeping the top k tokens or the best few beams.' },
      { term: 'priority queue', means: 'A queue where the most urgent item leaves first, not the oldest.', everyday: 'An emergency room: the worst case is seen first.', ai: 'Schedulers that run the most important job next.' },
      { term: 'root', means: 'The top node of a tree; here, the smallest item.', everyday: 'The top of a family tree.', ai: 'The first question in a decision tree.' },
    ],
    example: { title: 'Check index 1', steps: [
      'Index 1 holds “the” (0.05). Its children are at 2 × 1 + 1 = 3 and 4.',
      'Index 3 is cat (0.41), index 4 is a (0.18). Both are bigger than 0.05 ✓.',
      'Root sat (0.02) is the smallest; <code>heappop</code> returns it.',
    ] },
    note: { title: 'In AI', text: 'Top-k sampling keeps only the k most likely next tokens, and beam search keeps the best few partial sentences: both pick the top k from a large list, a job for a heap (heapq.nlargest).' },
    lines: block(11),
    facts: [
      { label: 'Smallest', value: 'heap[0]', hint: 'O(1)' },
      { label: 'push / pop', value: 'O(log n)', hot: true },
      { label: 'Children of i', value: '2i+1, 2i+2' },
      { label: 'Top 3', value: 'cat, dog, a' },
    ],
    view: () => row(
      col(
        heapTree(),
        cells({ title: 'the same heap as a list', items: HEAP.map(([tk, p]) => `${tk} ${p}`), tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'b' : i === 3 || i === 4 ? 'a' : '') }),
      ),
      col(
        codeBox(PY_HEAP, 'python', 'heap.py'),
        output(OUT_HEAP, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Two pointers',
    title: 'Interview patterns: hash map, two pointers, sliding window',
    kind: 'Step',
    body: [
      'Most coding-interview questions are a few patterns in disguise. The first instinct, checking every pair, is O(n²). Three patterns bring it down to <strong>O(n)</strong>.',
      '<strong>Hash map</strong>: to find two numbers that add up to 9, walk the list once and, for each x, ask a dict “have I seen 9 − x?”. Each question costs O(1). <strong>Two pointers</strong>: on a <em>sorted</em> list, start one pointer at each end. Too big? Move the right one in. Too small? Move the left one in. Three moves find 2 + 7.',
      '<strong>Sliding window</strong>: the best total over 3 days in a row. Instead of adding 3 numbers for every start, slide the window: add the day that enters and subtract the day that leaves. One pass gives the best, <strong>23</strong> (12 + 3 + 8).',
    ],
    example: { steps: [
      'dict: x = 2, 9 − 2 = 7 not seen; x = 7, 9 − 7 = 2 seen at index 0 → <strong>(0, 1)</strong>.',
      'Pointers: 2 + 15 = 17 too big → 2 + 11 = 13 too big → 2 + 7 = 9 ✓.',
      'Window sums: 18, 17, <strong>23</strong>, 12, 18 → best 23.',
      'Each pattern touches each item about once: O(n), not O(n²).',
    ] },
    note: { title: 'How to spot them', text: '“Find a pair or a match” → hash map. “Sorted list, pair or range” → two pointers. “Best or longest run in a row” → sliding window. Say the brute force first, then name the pattern that beats it.' },
    plain: [
      { term: 'hash map pattern', means: 'Remember what you have seen in a dict so each check is O(1).', everyday: 'Ticking names off a guest list instead of searching the room each time.', ai: 'Deduplicating examples, or matching ids across two files, in one pass.' },
      { term: 'two pointers', means: 'Two indexes that move toward each other (or together) through a sorted list.', everyday: 'Two people walking toward each other along a shelf sorted by price.', ai: 'Merging two sorted lists of results, as merge sort does.' },
      { term: 'sliding window', means: 'A run of items that moves one step at a time; update it by adding the new item and removing the old.', everyday: 'A 7-day average that adds today and drops last week’s day.', ai: 'Rolling averages of metrics, and chunking long text with overlap for RAG.' },
    ],
    lines: block(12),
    facts: [
      { label: 'Brute force', value: 'O(n²)', hint: 'every pair' },
      { label: 'Each pattern', value: 'O(n)', hot: true },
      { label: 'Pair for 9', value: 'indexes 0, 1' },
      { label: 'Best 3 days', value: '23' },
    ],
    view: () => row(
      col(
        cells({ title: 'two pointers on [2, 7, 11, 15]', sub: 'target 9', items: [2, 7, 11, 15], tone: (i) => (i < 2 ? 'keep' : 'null') }),
        table({ title: 'pointer moves', cols: ['lo', 'hi', 'sum', 'then'], wave: true,
          rows: [[0, 3, 17, 'too big: hi − 1'], [0, 2, 13, 'too big: hi − 1'], [0, 1, 9, 'found']], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        cells({ title: 'sales, window of 3', sub: 'best = 12 + 3 + 8', items: [4, 2, 12, 3, 8, 1, 9], tone: (i) => (i >= 2 && i <= 4 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_TWO, 'python', 'patterns.py'),
        output(OUT_TWO, { title: 'Output', tone: (i) => (i === 0 || i === 4 ? 'keep' : i === 5 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Trees',
    title: 'Binary search trees, traversal and BFS',
    kind: 'Concept',
    body: [
      'A <strong>binary tree</strong> is nodes where each has at most two children, left and right. In a <strong>binary search tree</strong> (BST) everything on the left is smaller and everything on the right is bigger. Finding 60 from the root 50: bigger, go right to 70; smaller, go left to 60. Each step drops half the tree, like binary search, so it is <strong>O(log n)</strong> when the tree is balanced.',
      'Visiting every node is a <strong>traversal</strong>. In-order (left, node, right) walks a BST in sorted order: 20, 30, … 80. <strong>Breadth-first search</strong> (BFS) uses a queue and visits one level at a time: [50], [30, 70], [20, 40, 60, 80]. <strong>Depth-first search</strong> (DFS) goes down one branch first, usually with recursion or a stack. Graphs use the same two searches (the Discrete Mathematics lesson).',
      'The catch: insert numbers that are already sorted and every node goes right. The “tree” becomes a chain of height <strong>7</strong> instead of 3, and search is O(n) again. Balanced trees (red-black, B-trees in databases) rebalance themselves to stop this.',
    ],
    example: { steps: [
      'Insert 50, 30, 70, 20, 40, 60, 80 → a full tree of height <strong>3</strong>.',
      'In-order: [20, 30, 40, 50, 60, 70, 80], sorted.',
      'BFS levels: [50] → [30, 70] → [20, 40, 60, 80].',
      'Insert 20, 30, … 80 in order → height <strong>7</strong>: a chain.',
    ] },
    note: { title: 'In AI', text: 'Decision trees and random forests are trees of yes / no questions. Database indexes are B-trees (the SQL lesson). Fast vector search (HNSW) walks a graph of nearby points, hopping to the closest neighbour each time.' },
    plain: [
      { term: 'binary search tree', means: 'A tree where left is always smaller and right always bigger, so search halves each step.', everyday: 'A guessing game: “higher or lower?” at every step.', ai: 'The same idea as the B-tree index behind database lookups.' },
      { term: 'height', means: 'The number of levels from the root down to the deepest node.', everyday: 'The number of generations in a family tree.', ai: 'A decision tree’s max_depth limits its height to stop overfitting.' },
      { term: 'BFS / DFS', means: 'BFS visits level by level with a queue; DFS goes deep down one branch first, with a stack or recursion.', everyday: 'BFS: ask all your friends, then their friends. DFS: follow one chain of friends to the end.', ai: 'Crawling linked pages, searching a knowledge graph, exploring game moves.' },
      { term: 'traversal (in-order)', means: 'A rule for visiting every node once; in-order goes left, node, right.', everyday: 'Reading a book’s chapters and sections in a fixed order.', ai: 'Walking a parse tree or a tree of tool calls in an agent.' },
    ],
    lines: block(13),
    facts: [
      { label: 'Search, balanced', value: 'O(log n)', hot: true },
      { label: 'Height (7 nodes)', value: '3' },
      { label: 'Sorted inserts', value: 'height 7', hint: 'O(n) again' },
      { label: 'In-order', value: 'sorted' },
    ],
    view: () => row(
      col(bstTree(), cells({ title: 'BFS levels', items: ['50', '30', '70', '20', '40', '60', '80'], gapAfter: [0, 2], tone: (i) => (i === 0 ? 'a' : i < 3 ? 'b' : 'keep') })),
      col(
        codeBox(PY_TREE, 'python', 'bst.py'),
        output(OUT_TREE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Choosing',
    title: 'Pick the structure for the question you ask most',
    kind: 'Why it matters',
    body: [
      'No structure is fast at everything. Ask what your code does most often, and pick the one where that is cheap. The table sums up this lesson.',
      'The most common mistake is <code>x in some_list</code> inside a loop. A list checks items one by one, O(n); a set hashes once, O(1). On a million words the list took <strong>20,906 µs</strong> and the set <strong>0.26 µs</strong>, about 80,000 times faster.',
      'Do that check for each of a million words and the list version takes almost 6 hours; the set version a quarter of a second. Same answer, one word changed in the code.',
    ],
    plain: [
      { term: 'set', means: 'A collection with no repeats and a fast “is it in?” check.', everyday: 'A guest list: a name is on it or not.', ai: 'Deduplicating training text, or checking a word against a vocabulary.' },
      { term: 'µs (microsecond)', means: 'One millionth of a second.', everyday: 'A blink takes about 100,000 µs.', ai: 'Small costs that add up when repeated a billion times in training.' },
    ],
    example: { title: 'Which one?', steps: [
      '“Have I seen this token before?” → <strong>set</strong>.',
      '“Count each word” → <strong>dict</strong> (or Counter). “Next job in arrival order” → <strong>deque</strong>.',
      '“Always the cheapest / most likely next” → <strong>heap</strong>. “Item number i” → <strong>list</strong>.',
    ] },
    note: { title: 'Measure', text: 'When in doubt, time it with timeit on data of the real size, as in these steps. A small test with 100 items hides O(n) costs that hurt at a million.' },
    lines: block(14),
    facts: [
      { label: 'list: x in', value: '20,906 µs' },
      { label: 'set: x in', value: '0.26 µs', hot: true },
      { label: 'Speed-up', value: '≈ 80,000×' },
      { label: 'Items', value: '1,000,000' },
    ],
    view: () => row(
      table({ title: 'cost of each operation', cols: ['operation', 'list', 'deque', 'dict / set', 'heap'], wave: true,
        rows: [
          ['get item i', 'O(1)', 'O(n)', '—', '—'],
          ['at the end', 'O(1)', 'O(1)', '—', '—'],
          ['at the front', 'O(n)', 'O(1)', '—', '—'],
          ['x in …', 'O(n)', 'O(n)', 'O(1)', 'O(n)'],
          ['add an item', 'O(1)', 'O(1)', 'O(1)', 'O(log n)'],
          ['smallest item', 'O(n)', 'O(n)', 'O(n)', 'O(1)'],
        ],
        cellTone: (i, j) => {
          const v = [['O(1)', 'O(n)', '—', '—'], ['O(1)', 'O(1)', '—', '—'], ['O(n)', 'O(1)', '—', '—'], ['O(n)', 'O(n)', 'O(1)', 'O(n)'], ['O(1)', 'O(1)', 'O(1)', 'O(log n)'], ['O(n)', 'O(n)', 'O(n)', 'O(1)']][i][j - 1];
          return j === 0 ? '' : v === 'O(1)' ? 'keep' : v === 'O(n)' ? 'null' : '';
        },
        rowTone: (i) => (i === 3 ? 'hot' : ''),
        caption: 'Green: same at any size. Rose: grows with n.' }),
      col(
        codeBox(PY_PICK, 'python', 'pick.py'),
        output(OUT_PICK, { title: 'Output: time per “in” check', tone: (i) => (i === 0 ? 'null' : 'keep') }),
        table({ title: 'a million checks', cols: ['', 'one check', '× 1,000,000'], wave: true,
          rows: [['list', '20,906 µs', '≈ 5.8 hours'], ['set', '0.26 µs', '≈ 0.26 s']],
          rowTone: (i) => (i === 1 ? 'keep' : ''), cellTone: (i, j) => (i === 0 && j > 0 ? 'null' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about data structures and algorithms',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose output proves it.',
      'For AI engineering roles the coding round is usually one or two of these patterns, not puzzles. The most asked are 4 (hash tables), 5 (two-sum), 9 (BFS) and 10 (top k). Always say the Big-O of your answer, time and memory, before they ask.',
    ],
    example: { title: 'Solving a live coding question, in four moves', steps: [
      'Repeat the question with one small example and its expected answer.',
      'Say the brute force and its Big-O.',
      'Name the pattern that beats it (hash map, two pointers, window, BFS, heap) and code it.',
      'Run your example by hand, then the edge cases: empty, one item, repeats.',
    ] },
    note: { title: 'Watch out', text: 'Big-O hides constants, and memory counts too. The dict in two-sum is O(n) extra memory; two pointers use O(1) but need a sorted list, and sorting costs O(n log n). Say the trade-off.' },
    view: () => row(col(...DSA_QA.slice(0, 5)), col(...DSA_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Write each one before you look at the answer. The answers were printed by running the solutions (the last part of the code panel); each runs on its own.',
      'These five use five different structures: a stack, a dict, a sliding window, a queue (BFS) and a heap. Together they cover most of what a first coding round asks.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Say the brute force and its Big-O first.',
      'Write the faster version without looking.',
      'Compare with the output line for that exercise (they start P1 … P5).',
      'Time yourself: aim for under 15 minutes each, talking as you go.',
    ] },
    note: { title: 'Stretch', text: 'Change islands() to use DFS with recursion instead of a queue. Then return the size of the biggest island as well as the count.' },
    lines: block(15),
    view: () => row(
      col(...DSA_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers' })),
    ),
  },
  ],
};
