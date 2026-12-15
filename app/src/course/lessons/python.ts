// 02 · Python: values and types, lists, dicts, tuples and sets, if/for,
// functions, defaults, *args/**kwargs, lambda, decorators and type hints,
// comprehensions, names and references, copies, files and JSON, errors,
// generators, then ten interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: a list is a row of boxes with its index numbers,
// a dict is a key → value table, a loop is a trace table. Every output below
// was printed by Python 3.10 (run, not typed); the tuples, function tricks,
// decorators and practice parts ran on Python 3.13. Only the traceback's file path
// was shortened to "vocab.py" and the generator's memory address to 0x….

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, cells, code as codeBox, col, output, refs, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- practice solutions (ran with Python 3.13)
const PY_PRACTICE = `# P1: word counts, top 2
from collections import Counter
text = "the cat sat on the mat the end"
counts = {}
for w in text.split():
    counts[w] = counts.get(w, 0) + 1
print("P1", counts["the"], Counter(text.split()).most_common(2))

# P2: remove repeats but keep the order
ids = [3, 1, 3, 2, 1, 4]
print("P2", sorted(set(ids)), list(dict.fromkeys(ids)))

# P3: a copy of a nested list
import copy
grid = [[0, 0], [0, 0]]
shallow = grid.copy()
deep = copy.deepcopy(grid)
grid[0][0] = 9
print("P3", shallow[0][0], deep[0][0])

# P4: a retry decorator
from functools import wraps
def retry(times):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except TimeoutError:
                    print(f"P4 try {attempt} failed")
            raise TimeoutError(f"gave up after {times}")
        return wrapper
    return deco

calls = iter([TimeoutError, TimeoutError, "ok"])
@retry(times=3)
def ask():
    r = next(calls)
    if r is TimeoutError:
        raise TimeoutError
    return r
print("P4", ask())

# P5: list vs generator memory
import sys
big_list = [x * x for x in range(1_000_000)]
big_gen = (x * x for x in range(1_000_000))
print("P5", sys.getsizeof(big_list), sys.getsizeof(big_gen), sum(big_gen) == sum(big_list))`;
const OUT_PRACTICE = `P1 3 [('the', 3), ('cat', 1)]
P2 [1, 2, 3, 4] [3, 1, 2, 4]
P3 9 0
P4 try 1 failed
P4 try 2 failed
P4 ok
P5 8448728 200 True`;

// ---------------------------------------------------------------- code panel
const code = `# values and types
lr = 3e-4                  # float
epochs = 20                # int
model = "gpt-small"        # str
use_gpu = True             # bool
type(lr)                   # <class 'float'>

# lists: ordered, counted from 0
tokens = ["the", "cat", "sat", "on", "the", "mat"]
tokens[0]                  # 'the'
tokens[-1]                 # 'mat'
tokens[1:3]                # ['cat', 'sat']
len(tokens)                # 6

# dicts: look a value up by its key
vocab = {"the": 0, "cat": 1, "sat": 2, "on": 3, "mat": 4}
ids = [vocab[t] for t in tokens]   # [0, 1, 2, 3, 0, 4]
vocab.get("dog", -1)       # -1: not in the vocab

# tuples and sets
shape = (32, 128)          # tuple: fixed once made
batch, dim = shape         # unpack: 32 and 128
uniq = set(tokens)         # set: no repeats, 5 words
"cat" in uniq              # True, and fast

# if and for: keep the confident predictions
scores = [0.92, 0.41, 0.77, 0.15, 0.68]
keep = []
for s in scores:
    if s >= 0.5:
        keep.append(s)
# keep: [0.92, 0.77, 0.68]

# functions: name a piece of work, reuse it
def accuracy(preds, labels):
    right = sum(p == y for p, y in zip(preds, labels))
    return right / len(labels)

accuracy([1, 0, 1, 1], [1, 0, 0, 1])   # 0.75

# *args, **kwargs, defaults, lambda
def train(model, lr=0.001, epochs=10): ...
train("mlp", **{"lr": 0.01, "epochs": 3})
best = max(runs, key=lambda r: r[1])   # ('b', 0.93)
def add(x, seen=None):     # never seen=[]: shared by every call
    seen = [] if seen is None else seen

# decorators and type hints
@timed                     # same as embed = timed(embed)
def embed(texts: list[str]) -> list[int]:
    return [len(t) for t in texts]

# comprehensions: a loop in one line
words = ["The", "Cat", "sat!", "42", "on"]
clean = [w.lower() for w in words if w.isalpha()]
# ['the', 'cat', 'on']

# names point at objects
a = [1, 2, 3]
b = a                      # not a copy: same list
b.append(4)
a                          # [1, 2, 3, 4]
c = a.copy()               # a real, separate copy

# files and JSON: one example per line
import json
with open("train.jsonl") as f:
    rows = [json.loads(line) for line in f]
rows[0]                    # {'text': 'great film', 'label': 1}

# errors: retry a model API call that times out
import time
for attempt in range(3):
    try:
        reply = call_model(prompt)
        break                      # it worked: stop retrying
    except TimeoutError:
        time.sleep(2 ** attempt)   # wait 1 s, then 2 s, …

# generators: hand out one batch at a time
def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

for batch in batches(list(range(10)), 4):
    print(batch)   # [0, 1, 2, 3]  [4, 5, 6, 7]  [8, 9]

# practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_VALUES = `lr = 3e-4
epochs = 20
model = "gpt-small"
use_gpu = True

print(lr, type(lr))
print(epochs, type(epochs))
print(model, type(model))
print(use_gpu, type(use_gpu))
print(epochs * 2, epochs / 8, "gpt" + "-2")`;
const OUT_VALUES = `0.0003 <class 'float'>
20 <class 'int'>
gpt-small <class 'str'>
True <class 'bool'>
40 2.5 gpt-2`;

const PY_LIST = `tokens = ["the", "cat", "sat", "on", "the", "mat"]
print(tokens[0])
print(tokens[-1])
print(tokens[1:3])
print(len(tokens))
tokens.append(".")
print(tokens)`;
const OUT_LIST = `the
mat
['cat', 'sat']
6
['the', 'cat', 'sat', 'on', 'the', 'mat', '.']`;

const PY_DICT = `vocab = {"the": 0, "cat": 1, "sat": 2, "on": 3, "mat": 4}
tokens = ["the", "cat", "sat", "on", "the", "mat"]
print(vocab["cat"])
ids = [vocab[t] for t in tokens]
print(ids)
print(vocab.get("dog", -1))
print("dog" in vocab)
vocab["dog"]`;
const OUT_DICT = `1
[0, 1, 2, 3, 0, 4]
-1
False
Traceback (most recent call last):
  File "vocab.py", line 8, in <module>
    vocab["dog"]
KeyError: 'dog'`;

const PY_TUP = `shape = (32, 128)              # tuple: fixed, can't change
batch, dim = shape             # unpack into two names
print(batch, dim)
try:
    shape[0] = 64
except TypeError as e:
    print("TypeError:", e)

tokens = ["the", "cat", "sat", "on", "the", "mat"]
uniq = set(tokens)             # set: no repeats, no order
print(len(tokens), len(uniq))
print("cat" in uniq, "dog" in uniq)
a = {"the", "cat", "sat"}
b = {"the", "dog", "sat"}
print(sorted(a & b), sorted(a | b), sorted(a - b))
print({shape: "ok"}[(32, 128)])   # a tuple can be a dict key`;
const OUT_TUP = `32 128
TypeError: 'tuple' object does not support item assignment
6 5
True False
['sat', 'the'] ['cat', 'dog', 'sat', 'the'] ['cat']
ok`;

const PY_LOOP = `scores = [0.92, 0.41, 0.77, 0.15, 0.68]
keep = []
for s in scores:
    if s >= 0.5:
        keep.append(s)
print(keep)`;

const PY_FUNC = `def accuracy(preds, labels):
    right = sum(p == y for p, y in zip(preds, labels))
    return right / len(labels)

print(list(zip([1, 0, 1, 1], [1, 0, 0, 1])))
print(accuracy([1, 0, 1, 1], [1, 0, 0, 1]))`;
const OUT_FUNC = `[(1, 1), (0, 0), (1, 0), (1, 1)]
0.75`;

const PY_FN = `def log(*args, **kwargs):          # any number of values, any named options
    print(args, kwargs)

log(1, 2, lr=0.1)

def train(model, lr=0.001, epochs=10):
    return f"{model}: lr={lr}, epochs={epochs}"

cfg = {"lr": 0.01, "epochs": 3}
print(train("mlp", **cfg))         # ** spreads a dict into named arguments

runs = [("a", 0.81), ("b", 0.93), ("c", 0.77)]
print(sorted(runs, key=lambda r: r[1], reverse=True))
print(max(runs, key=lambda r: r[1])[0])

def add_bad(x, seen=[]):           # bug: one list shared by every call
    seen.append(x)
    return seen
print(add_bad(1), add_bad(2))

def add_ok(x, seen=None):          # fix: a fresh list each call
    seen = [] if seen is None else seen
    seen.append(x)
    return seen
print(add_ok(1), add_ok(2))`;
const OUT_FN = `(1, 2) {'lr': 0.1}
mlp: lr=0.01, epochs=3
[('b', 0.93), ('a', 0.81), ('c', 0.77)]
b
[1, 2] [1, 2]
[1] [2]`;

const PY_DECO = `import time
from functools import wraps

def timed(fn):                     # a decorator wraps a function
    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        ms = (time.perf_counter() - start) * 1000
        print(f"{fn.__name__} took {ms:.0f} ms")
        return result
    return wrapper

@timed                             # same as: embed = timed(embed)
def embed(texts: list[str]) -> list[int]:
    time.sleep(0.05)
    return [len(t) for t in texts]

print(embed(["hi", "hello"]))
print(embed.__name__, embed.__annotations__)`;
const OUT_DECO = `embed took 50 ms
[2, 5]
embed {'texts': list[str], 'return': list[int]}`;

const PY_COMP = `words = ["The", "Cat", "sat!", "42", "on"]
clean = [w.lower() for w in words if w.isalpha()]
print(clean)
print([w.isalpha() for w in words])`;
const OUT_COMP = `['the', 'cat', 'on']
[True, True, False, False, True]`;

const PY_REF = `a = [1, 2, 3]
b = a
b.append(4)
print(a)
print(a is b)`;

const PY_COPY = `${PY_REF}
c = a.copy()
c.append(5)
print(a)
print(c)
print(a is c, a == c[:4])`;
const OUT_COPY = `[1, 2, 3, 4]
True
[1, 2, 3, 4]
[1, 2, 3, 4, 5]
False True`;

const FILE_JSONL = `{"text": "great film", "label": 1}
{"text": "boring", "label": 0}
{"text": "loved it", "label": 1}`;
const PY_FILE = `import json
with open("train.jsonl") as f:
    rows = [json.loads(line) for line in f]
print(len(rows))
print(rows[0])
print(rows[0]["text"], rows[0]["label"])
print(sum(r["label"] for r in rows))`;
const OUT_FILE = `3
{'text': 'great film', 'label': 1}
great film 1
2`;

const PY_RETRY = `import time
replies = iter([TimeoutError, TimeoutError, "Paris"])
def call_model(prompt):          # fake API: times out twice
    r = next(replies)
    if r is TimeoutError: raise TimeoutError("no reply in 30 s")
    return r

for attempt in range(3):
    try:
        reply = call_model("Capital of France?")
        print(f"try {attempt + 1} ok: {reply}")
        break
    except TimeoutError as e:
        print(f"try {attempt + 1} failed: {e}, wait {2 ** attempt} s")
        time.sleep(2 ** attempt)`;
const OUT_RETRY = `try 1 failed: no reply in 30 s, wait 1 s
try 2 failed: no reply in 30 s, wait 2 s
try 3 ok: Paris`;

const PY_GEN = `def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

for batch in batches(list(range(10)), 4):
    print(batch)

g = batches(list(range(10)), 4)
print(g)
print(next(g))`;
const OUT_GEN = `[0, 1, 2, 3]
[4, 5, 6, 7]
[8, 9]
<generator object batches at 0x…>
[0, 1, 2, 3]`;

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const PY_QA = [
  card('1. List, tuple, set or dict: when do you use each?', 'List: an ordered group that changes, like tokens (step 2). Tuple: a fixed group, like a shape (32, 128) (step 4). Set: unique items and fast “is it in?” checks, 6 tokens → 5 (step 4). Dict: look a value up by key, like a vocabulary (step 3).'),
  card('2. Mutable versus immutable?', 'Mutable objects change in place: list, dict, set. Immutable ones cannot: int, float, str, tuple; “changing” them makes a new object. Only immutable values can be dict keys or set items, which is why a tuple can be a key and a list cannot (step 4).'),
  card('3. What is the difference between == and is?', '== asks “equal values?”; is asks “the very same object?”. After b = a both names point at one list, so a is b is True; a.copy() is equal but a separate object, so is gives False (steps 10 and 11). Use is only for None: if x is None.'),
  card('4. Shallow copy versus deep copy?', 'A shallow copy (list.copy(), list(a), a[:]) makes a new outer list but shares the inner objects. Change grid[0][0] and the shallow copy sees 9; copy.deepcopy copies all the way down and still shows 0 (practice 3).'),
  card('5. What is wrong with def f(x, seen=[])?', 'The default list is made once, when Python reads the def, and every call shares it: add_bad(1), add_bad(2) gives [1, 2] [1, 2] (step 7). Use seen=None and make a new list inside.'),
  card('6. What are *args and **kwargs?', '*args gathers extra values into a tuple, **kwargs gathers named options into a dict: log(1, 2, lr=0.1) gets (1, 2) and {\'lr\': 0.1}. In a call, ** spreads a dict into named arguments: train("mlp", **cfg) (step 7).'),
  card('7. What is a decorator? Give a real one.', 'A function that takes a function and returns a wrapped one; @timed is short for embed = timed(embed) (step 8). The wrapper takes *args, **kwargs and uses @wraps to keep the name. Real ones: @torch.no_grad(), @app.post, @lru_cache, a retry decorator (practice 4).'),
  card('8. Generator versus list?', 'A list holds every item in memory; a generator makes one item at a time with yield and pauses in between (step 14). A million squares: 8,448,728 bytes as a list, 200 bytes as a generator (practice 5). The catch: a generator can be looped over only once.'),
  card('9. How do you handle errors and clean up?', 'try runs code that might fail, except catches one kind of error, else runs if nothing failed, finally always runs. Retry with a growing wait for flaky APIs (step 13). with open(…) closes the file even after an error (step 12); that is a context manager.'),
  card('10. What is the GIL, and how do you make Python faster?', 'The Global Interpreter Lock lets one thread run Python code at a time. Waiting on the network releases it, so threads or asyncio speed up many API calls (Python APIs lesson). For heavy maths, use processes or NumPy and PyTorch, whose C code runs outside the lock. Newer Python versions offer an optional build without the GIL, but the default still has it.'),
];

const PY_PRACTICE_CARDS = [
  card('1. Count words', 'Count each word in "the cat sat on the mat the end" with a dict and .get, then with collections.Counter. How many times does “the” appear, and what are the top 2?'),
  card('2. Remove repeats', 'From [3, 1, 3, 2, 1, 4] remove the repeats twice: once with a set (what happens to the order?) and once keeping the first-seen order.'),
  card('3. A nested copy', 'grid = [[0, 0], [0, 0]]. Make a shallow copy and a deep copy, then set grid[0][0] = 9. What does each copy show at [0][0]? Why?'),
  card('4. A retry decorator', 'Write @retry(times=3) that calls the function again when it raises TimeoutError and gives up after 3 tries. Test it on a fake call that fails twice.'),
  card('5. List versus generator', 'Make a million squares as a list and as a generator. Compare their sizes with sys.getsizeof, and check that both add up to the same total.'),
  card('6. Say it out loud', 'Explain to a junior developer, in plain words, why def f(x, seen=[]) is a bug, what it prints after two calls, and how you fix it.', 'keep'),
];

// ---------------------------------------------------------------- data
const tokens = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
const q = (s: string) => `'${s}'`;
const vocab: [string, number][] = [['the', 0], ['cat', 1], ['sat', 2], ['on', 3], ['mat', 4]];
const scores = [0.92, 0.41, 0.77, 0.15, 0.68];
const preds = [1, 0, 1, 1];
const labels = [1, 0, 0, 1];
const words = ['The', 'Cat', 'sat!', '42', 'on'];
const isAlpha = (w: string) => /^[A-Za-z]+$/.test(w);
const batchTone = (i: number): Tone => (['a', 'b', 'keep'] as Tone[])[Math.floor(i / 4)];

/** The loop's state after each pass. */
const keepAfter = scores.reduce<number[][]>((acc, s) => {
  const prev = acc.length ? acc[acc.length - 1] : [];
  acc.push(s >= 0.5 ? [...prev, s] : prev);
  return acc;
}, []);

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-python',
  code,
  factsTitle: 'In memory',
  factsFoot: 'Python is the language of AI: models, data and APIs are all driven from it.',
  steps: [
  {
    label: 'Values',
    title: 'Values and their types',
    kind: 'Concept',
    body: [
      'A <strong>variable</strong> is a name for a value. <code>lr = 3e-4</code> puts the value 0.0003 in memory and lets you call it <code>lr</code> from then on. The <code>=</code> means “store this under that name”, not “is equal to”.',
      'Every value has a <strong>type</strong>, and the type decides what you can do with it. The four you meet first: <strong>int</strong> (whole numbers), <strong>float</strong> (numbers with a decimal point), <strong>str</strong> (text, in quotes) and <strong>bool</strong> (<code>True</code> or <code>False</code>). <code>type(x)</code> tells you which one you have.',
      'Operators follow the type: <code>20 * 2</code> is 40, <code>20 / 8</code> always gives a float (2.5), and <code>+</code> on two strings joins them.',
    ],
    example: { steps: [
      '<code>3e-4</code> means 3 × 10⁻⁴ = 0.0003, so Python prints <code>0.0003</code> and its type is float.',
      '<code>epochs * 2</code> → 20 × 2 = <strong>40</strong> (int stays int).',
      '<code>epochs / 8</code> → 20 ÷ 8 = <strong>2.5</strong> (division gives a float).',
      '<code>"gpt" + "-2"</code> → <strong>gpt-2</strong> (strings are joined).',
    ] },
    note: { title: 'In AI', text: 'A training run is set up with exactly these: a float learning rate, an int number of epochs, a str model name and a bool for the GPU.' },
    plain: [
      { term: 'variable', means: 'A name you give a value so you can use it later; = means “store this under that name”.', everyday: 'A labelled jar: the label “sugar” lets you find what is inside.', ai: 'lr = 3e-4 stores the learning rate once; the training code reads lr wherever it needs it.' },
      { term: 'type', means: 'The kind of value something is; it decides what you can do with it.', everyday: 'You can add two prices, but you can’t add two names, only join them.', ai: 'Many model errors are a wrong type, like passing the text “20” where the number 20 is needed.' },
      { term: 'int / float', means: 'int: a whole number like 20. float: a number with a decimal point like 0.0003.', everyday: 'int: 3 people in a room. float: 1.75 m tall.', ai: 'Epochs and batch sizes are ints; weights, losses and learning rates are floats.' },
      { term: 'str / bool', means: 'str: text in quotes. bool: one of two values, True or False.', everyday: 'str: the name on a parcel. bool: a light switch that is on or off.', ai: 'Prompts and model names are strings; settings like use_gpu = True are bools.' },
    ],
    lines: span(code, '# values and types', 'type(lr)'),
    facts: [
      { label: 'lr', value: '3e-4', hint: 'float = 0.0003' },
      { label: 'epochs', value: '20', hint: 'int' },
      { label: 'model', value: '"gpt-small"', hint: 'str' },
      { label: 'use_gpu', value: 'True', hint: 'bool', hot: true },
    ],
    view: () => row(
      table({ title: 'variables', sub: 'in memory', cols: ['name', 'value', 'type'], wave: true,
        rows: [['lr', '0.0003', 'float'], ['epochs', '20', 'int'], ['model', "'gpt-small'", 'str'], ['use_gpu', 'True', 'bool']],
        colTone: (j) => (j === 2 ? 'hot' : ''),
        caption: 'Each name points at one value. The <strong>type</strong> column is what <code>type()</code> returns.' }),
      col(
        codeBox(PY_VALUES, 'python', 'values.py'),
        output(OUT_VALUES, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Lists',
    title: 'Lists: values in order',
    kind: 'Concept',
    body: [
      'A <strong>list</strong> keeps values in order, in square brackets. Each box below is one item; the grey number under it is its <strong>index</strong> (position). Python counts from <strong>0</strong>, so the first item is <code>tokens[0]</code>.',
      'Negative indexes count from the end (amber numbers): <code>tokens[-1]</code> is the last item. A <strong>slice</strong> <code>tokens[1:3]</code> takes a piece: it starts at index 1 and stops <em>before</em> index 3, so you get items 1 and 2.',
      'Lists can grow: <code>tokens.append(".")</code> adds an item at the end. <code>len(tokens)</code> counts the items.',
    ],
    example: { steps: [
      '<code>tokens[0]</code> → box 0 → <strong>the</strong>.',
      '<code>tokens[-1]</code> → the last box (index 5, or −1) → <strong>mat</strong>.',
      '<code>tokens[1:3]</code> → boxes 1 and 2 (3 is not included) → <strong>[\'cat\', \'sat\']</strong>.',
      '<code>len(tokens)</code> → 6 boxes → <strong>6</strong>. After append there are 7.',
    ] },
    note: { title: 'In AI', text: 'A sentence becomes a list of tokens before a language model sees it. Slicing cuts long texts to the model’s context length.' },
    plain: [
      { term: 'list', means: 'Several values kept in order inside square brackets.', everyday: 'A numbered queue at a counter: 6 people, each in one spot.', ai: 'A sentence is split into a list of tokens before a model reads it.' },
      { term: 'index', means: 'The position of an item, counted from 0; −1 means the last item, −2 the one before.', everyday: 'Floors in a lift where the ground floor is 0, so the 3rd floor up is floor 2.', ai: 'tokens[-1] reads the last token, the one a language model predicts after.' },
      { term: 'slice', means: 'A piece of a list: [1:3] starts at index 1 and stops before index 3.', everyday: 'Cutting slices 1 and 2 from a loaf, but not slice 3.', ai: 'text[:512] cuts a long input to fit the model’s context length.' },
      { term: 'append / len', means: 'append adds one item at the end; len counts how many items there are.', everyday: 'A new person joins the back of the queue; you count 7 people now.', ai: 'Results from each batch are appended to a list; len gives the number of examples.' },
    ],
    lines: span(code, '# lists', 'len(tokens)'),
    facts: [
      { label: 'len(tokens)', value: '6' },
      { label: 'tokens[0]', value: "'the'" },
      { label: 'tokens[-1]', value: "'mat'" },
      { label: 'tokens[1:3]', value: "['cat', 'sat']", hot: true },
    ],
    view: () => col(
      row(cells({ title: 'tokens', sub: 'list · 6 items', items: tokens.map(q), neg: true,
        tone: (i) => (i === 1 || i === 2 ? 'hot' : i === 0 || i === 5 ? 'a' : ''),
        caption: 'Blue: the slice <code>tokens[1:3]</code>. Amber: <code>tokens[0]</code> and <code>tokens[-1]</code>.' })),
      row(
        codeBox(PY_LIST, 'python', 'tokens.py'),
        arrow('run'),
        output(OUT_LIST, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Dicts',
    title: 'Dicts: look things up by key',
    kind: 'Concept',
    body: [
      'A <strong>dict</strong> stores pairs: a <strong>key</strong> and its <strong>value</strong>, written <code>{"cat": 1}</code>. You look a value up by its key: <code>vocab["cat"]</code> gives 1. Python jumps straight to the key; it does not read the pairs one by one, so lookups stay fast even with a million keys.',
      'Keys are unique: one key, one value. Asking for a key that is not there is an error (<code>KeyError</code>, last lines of the output). <code>vocab.get("dog", -1)</code> returns a default instead, and <code>"dog" in vocab</code> checks first.',
    ],
    example: { steps: [
      'tokens: the, cat, sat, on, the, mat.',
      'Look each one up: the → 0, cat → 1, sat → 2, on → 3, the → 0, mat → 4.',
      'Result: <strong>[0, 1, 2, 3, 0, 4]</strong>. Both “the” get the same id, 0.',
      '<code>vocab["dog"]</code>: no such key → <strong>KeyError</strong>; <code>get</code> returns −1 instead.',
    ] },
    note: { title: 'In AI', text: 'A tokenizer’s vocabulary is a dict from token to id. Turning tokens into ids is the first thing every model input goes through.' },
    plain: [
      { term: 'dict', means: 'A collection of pairs where you find a value by its name (key), not by position.', everyday: 'A phone book: look up “Ana” and get her number straight away.', ai: 'A tokenizer’s vocabulary is a dict: token → id, like "cat" → 1.' },
      { term: 'key / value', means: 'The key is the name you look up; the value is what is stored under it. Each key appears once.', everyday: 'A coat check: ticket 12 (key) gets you your coat (value).', ai: 'A model config is a dict of keys like "lr" with values like 0.0003.' },
      { term: 'KeyError / .get', means: 'Asking for a missing key stops with KeyError; .get(key, default) returns the default instead.', everyday: 'Asking for ticket 99 at the coat check: an error, unless they just say “no coat”.', ai: 'Unknown words get a fallback id, like vocab.get(word, -1), instead of crashing.' },
      { term: '[vocab[t] for t in tokens]', means: 'A one-line loop that builds a new list: look up each t and collect the answers.', everyday: 'Reading 6 names off a list and writing each one’s phone number next to it.', ai: 'Turning every token into its id this way is the first step of feeding text to a model.' },
    ],
    lines: span(code, '# dicts', 'vocab.get'),
    facts: [
      { label: 'Keys', value: '5' },
      { label: 'vocab["cat"]', value: '1' },
      { label: 'ids', value: '[0, 1, 2, 3, 0, 4]', hot: true },
      { label: 'vocab.get("dog", -1)', value: '−1' },
    ],
    view: () => col(row(
      table({ title: 'vocab', sub: 'dict · 5 keys', cols: ['key', 'value'], rows: vocab.map(([k, v]) => [q(k), v]), wave: true,
        rowTone: (i) => (i === 1 ? 'hot' : ''), colTone: (j) => (j === 0 ? 'a' : '') }),
      col(
        cells({ title: 'tokens', items: tokens.map(q), index: false, tone: (i) => (i === 1 ? 'hot' : '') }),
        arrow('vocab[t] for each t', true),
        cells({ title: 'ids', items: [0, 1, 2, 3, 0, 4], tone: (i) => (i === 1 ? 'hot' : '') }),
      ),
    ), row(
      codeBox(PY_DICT, 'python', 'vocab.py'),
      output(OUT_DICT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 7 ? 'drop' : '') }),
    )),
  },
  {
    label: 'Tuples & sets',
    title: 'Tuples and sets: fixed groups and unique items',
    kind: 'Concept',
    body: [
      'A <strong>tuple</strong> is written with round brackets, <code>(32, 128)</code>. It is like a list, but once made it <strong>cannot change</strong>: setting <code>shape[0] = 64</code> fails with a TypeError (second output line). Python itself uses tuples for things that belong together and should stay fixed, like a tensor’s shape. You can <strong>unpack</strong> one into names in one line: <code>batch, dim = shape</code>.',
      'A <strong>set</strong> keeps each item <strong>once</strong> and has no order. <code>set(tokens)</code> turns 6 tokens into 5, because “the” appears twice. Asking <code>"cat" in uniq</code> is fast, like a dict lookup, and sets can be combined: <code>&amp;</code> keeps what both have, <code>|</code> joins them, <code>-</code> keeps what only the first has.',
      'Because a tuple cannot change, it can be a <strong>dict key</strong>; a list cannot. This is the difference between <strong>immutable</strong> (tuple, str, int) and <strong>mutable</strong> (list, dict, set) objects, and interviewers ask about it often.',
    ],
    example: { steps: [
      'shape = (32, 128) → batch = 32, dim = 128.',
      'shape[0] = 64 → <strong>TypeError</strong>: a tuple cannot change.',
      'tokens has 6 items, set(tokens) has <strong>5</strong>: the second “the” is dropped.',
      'a = {the, cat, sat}, b = {the, dog, sat}: a &amp; b = {sat, the}, a | b has 4 words, a − b = {cat}.',
    ] },
    note: { title: 'In AI', text: 'Tensor shapes are tuples. Sets count a vocabulary’s unique words and remove repeated examples from a dataset.' },
    plain: [
      { term: 'tuple', means: 'An ordered group in round brackets that cannot change after it is made.', everyday: 'A printed date of birth: day, month, year, fixed.', ai: 'x.shape is a tuple like (32, 128): 32 examples, 128 numbers each.' },
      { term: 'unpacking', means: 'Giving each item of a tuple or list its own name in one line: a, b = (1, 2).', everyday: 'Handing out two cards, one to each of two people.', ai: 'batch, dim = x.shape, or for i, row in enumerate(rows).' },
      { term: 'set', means: 'A group that keeps each item once, has no order and answers “is x in it?” fast.', everyday: 'A guest list: a name appears once, however many times it was written.', ai: 'set(words) gives the unique words, the start of a vocabulary.' },
      { term: 'mutable / immutable', means: 'Mutable objects (list, dict, set) can change in place; immutable ones (tuple, str, int) cannot.', everyday: 'A whiteboard you can wipe versus a printed page.', ai: 'Only immutable values can be dict keys or set items, like a (user, item) tuple as a key.' },
    ],
    lines: span(code, '# tuples and sets', '"cat" in uniq'),
    facts: [
      { label: 'shape', value: '(32, 128)', hint: 'tuple' },
      { label: 'len(tokens)', value: '6' },
      { label: 'len(set(tokens))', value: '5', hot: true },
      { label: 'a & b', value: "{'sat', 'the'}" },
    ],
    view: () => col(row(
      col(
        cells({ title: 'tokens', sub: 'list · 6 items', items: tokens.map(q), tone: (i) => (i === 4 ? 'drop' : '') }),
        arrow('set(tokens)', true),
        cells({ title: 'uniq', sub: 'set · 5 items, no order', items: ['the', 'cat', 'sat', 'on', 'mat'].map(q), index: false, tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
      table({ title: 'set operations', sub: 'a = {the, cat, sat}, b = {the, dog, sat}', cols: ['write', 'means', 'result'], wave: true,
        rows: [['a & b', 'in both', "{'sat', 'the'}"], ['a | b', 'in either', '4 words'], ['a - b', 'only in a', "{'cat'}"], ['"cat" in a', 'is it there?', 'True']],
        rowTone: (i) => (i === 0 ? 'hot' : '') }),
    ), row(
      codeBox(PY_TUP, 'python', 'shapes.py'),
      output(OUT_TUP, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'hot' : '') }),
    )),
  },
  {
    label: 'If & for',
    title: 'Loops and decisions',
    kind: 'Step',
    body: [
      '<code>for s in scores:</code> runs the indented lines once for <strong>each</strong> item, with <code>s</code> set to that item. <code>if s >= 0.5:</code> runs its own indented line only when the test is <code>True</code>.',
      'The table is a <strong>trace</strong>: one row per pass of the loop, showing the value of <code>s</code>, the result of the test, and what <code>keep</code> holds after that pass. Tracing a loop like this by hand is the fastest way to understand (or debug) it.',
      'The indentation is part of the code: it is how Python knows which lines are inside the loop and which are inside the <code>if</code>.',
    ],
    example: { steps: [
      'Pass 1: s = 0.92 → 0.92 ≥ 0.5 is True → keep = [0.92].',
      'Pass 2: s = 0.41 → False → keep does not change.',
      'Passes 3–5: 0.77 kept, 0.15 skipped, 0.68 kept.',
      'After the loop: keep = <strong>[0.92, 0.77, 0.68]</strong>.',
    ] },
    note: { title: 'In AI', text: 'Keeping only predictions above a confidence threshold is how a classifier decides what to report, and how low-quality data is filtered out.' },
    plain: [
      { term: 'for loop', means: 'Runs the same lines once for each item, with a name like s set to that item.', everyday: 'Checking 5 exam papers one by one, the same way each time.', ai: 'Training is a for loop: one pass over the data per epoch.' },
      { term: 'if / condition', means: 'if runs its lines only when the test after it, like s >= 0.5, is True.', everyday: 'If it rains, take an umbrella; otherwise do nothing.', ai: 'if score >= 0.5: label it spam. The 0.5 cut-off is the threshold.' },
      { term: 'indentation', means: 'Spaces at the start of a line; they show which lines belong inside a for or an if.', everyday: 'Sub-points in a list, pushed right under the point they belong to.', ai: 'A wrongly indented line in a training loop runs once instead of every step.' },
      { term: 'trace', means: 'A table that writes down every value after each pass of a loop.', everyday: 'A bank statement: one row per payment, with the balance after it.', ai: 'Printing the loss after each step is a trace of training, used to spot problems.' },
    ],
    lines: span(code, '# if and for', '# keep:'),
    facts: [
      { label: 'Scores', value: '5' },
      { label: 'Threshold', value: '0.5' },
      { label: 'Kept', value: '3', hot: true },
      { label: 'keep', value: '[0.92, 0.77, 0.68]' },
    ],
    view: () => col(codeBox(PY_LOOP, 'python', 'keep.py'), row(
      table({ title: 'trace', sub: 'one row per pass', cols: ['s', 's >= 0.5', 'keep after'], wave: true,
        lead: (i) => `pass ${i + 1}`,
        rows: scores.map((s, i) => [s, s >= 0.5 ? 'True' : 'False', `[${keepAfter[i].join(', ')}]`]),
        rowTone: (i) => (scores[i] >= 0.5 ? 'keep' : ''),
        cellTone: (i, j) => (j === 1 && scores[i] < 0.5 ? 'drop' : '') }),
      arrow('print(keep)'),
      output('[0.92, 0.77, 0.68]', { title: 'Output', tone: () => 'keep' }),
    )),
  },
  {
    label: 'Functions',
    title: 'Functions: name a piece of work',
    kind: 'Step',
    body: [
      '<code>def</code> creates a <strong>function</strong>: a named piece of work. Values go in through <strong>parameters</strong> (<code>preds</code>, <code>labels</code>) and one value comes out with <code>return</code>. Write it once, call it anywhere.',
      '<code>zip(preds, labels)</code> pairs the two lists item by item: the first with the first, the second with the second. <code>p == y</code> is <code>True</code> when a pair matches, and <code>sum</code> counts each <code>True</code> as 1.',
    ],
    example: { steps: [
      'zip makes 4 pairs: (1, 1), (0, 0), (1, 0), (1, 1).',
      'Matches: yes, yes, no, yes → right = 3.',
      'len(labels) = 4, so return 3 / 4 = <strong>0.75</strong>.',
    ] },
    note: { title: 'In AI', text: 'Metrics, data cleaning and training steps are all functions. Small functions with clear names are what make an ML project easy to change.' },
    plain: [
      { term: 'function (def)', means: 'def gives a name to a piece of work so you can run it again with one line.', everyday: 'A recipe card: write it once, then just say “make pancakes”.', ai: 'accuracy(), train() and clean_text() are functions you call again and again.' },
      { term: 'parameter / return', means: 'Parameters are the inputs a function gets; return sends one answer back out.', everyday: 'A juicer: oranges go in (parameters), juice comes out (return).', ai: 'A metric takes predictions and labels as parameters and returns one score.' },
      { term: 'zip', means: 'Pairs two lists item by item: first with first, second with second.', everyday: 'Matching each left shoe to its right shoe in a row of 4 pairs.', ai: 'zip(preds, labels) lines up each model answer with the right answer.' },
      { term: 'sum of True / False', means: 'sum counts True as 1 and False as 0, so it counts how many tests passed.', everyday: 'Counting raised hands: 3 hands up out of 4 people.', ai: 'sum(p == y ...) counts correct predictions; divide by the total to get accuracy.' },
    ],
    lines: span(code, 'def accuracy', 'accuracy([1, 0, 1, 1]'),
    facts: [
      { label: 'Pairs', value: '4' },
      { label: 'Matches', value: '3' },
      { label: 'Misses', value: '1', hint: 'index 2' },
      { label: 'Returns', value: '0.75', hot: true },
    ],
    view: () => col(
      codeBox(PY_FUNC, 'python', 'accuracy.py'),
      row(
        table({ title: 'zip(preds, labels)', cols: ['p', 'y'], wave: true, lead: (i) => String(i),
          rows: preds.map((p, i) => [p, labels[i]]),
          rowTone: (i) => (preds[i] === labels[i] ? 'keep' : ''),
          check: { head: 'p == y', cell: (i) => (preds[i] === labels[i] ? 'True ✓' : 'False ✗'), tone: (i) => (preds[i] === labels[i] ? 'keep' : 'drop') } }),
        arrow('3 True of 4'),
        callout('right / len(labels) = 3 / 4 = <strong>0.75</strong>', 'keep'),
        output(OUT_FUNC, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Function tricks',
    title: 'Defaults, *args, **kwargs, lambda and one famous bug',
    kind: 'Step',
    body: [
      'A parameter can have a <strong>default</strong>: <code>def train(model, lr=0.001, epochs=10)</code> works with just a model, and you name only what you change. <code>*args</code> collects any number of extra values into a <strong>tuple</strong>, and <code>**kwargs</code> collects named options into a <strong>dict</strong> (first output line). The other way round, <code>**cfg</code> spreads a dict back out into named arguments, so a config dict can feed a function directly.',
      'A <strong>lambda</strong> is a tiny function with no name, written in one line. Its most common use is <code>key=</code>: <code>sorted(runs, key=lambda r: r[1], reverse=True)</code> sorts the runs by their score, and <code>max(runs, key=…)</code> picks the best one, “b”.',
      'The bug: a default is made <strong>once</strong>, when Python reads the <code>def</code>, not on every call. So <code>seen=[]</code> is one list shared by every call: the second call still sees the 1 from the first, and both print <code>[1, 2]</code>. The fix is <code>seen=None</code> and a new list inside. This is one of the most asked Python interview questions.',
    ],
    example: { steps: [
      'log(1, 2, lr=0.1) → args = (1, 2), kwargs = {\'lr\': 0.1}.',
      'train("mlp", **{"lr": 0.01, "epochs": 3}) → lr=0.01, epochs=3.',
      'Sort by score, highest first: b 0.93, a 0.81, c 0.77; max → <strong>b</strong>.',
      'add_bad(1), add_bad(2) → <strong>[1, 2] [1, 2]</strong>: one shared list. add_ok → [1] [2].',
    ] },
    note: { title: 'In AI', text: 'Libraries pass **kwargs everywhere: model(**inputs) in Hugging Face spreads a dict of tensors into named arguments. key=lambda is how you sort runs, results or retrieved chunks by score.' },
    plain: [
      { term: 'default value', means: 'A value a parameter takes when the caller leaves it out: lr=0.001.', everyday: 'Coffee comes with milk unless you say “black”.', ai: 'Training functions take dozens of options; defaults let you change only one or two.' },
      { term: '*args / **kwargs', means: '*args gathers extra values into a tuple; **kwargs gathers named options into a dict. ** also spreads a dict out into named arguments.', everyday: 'A bag that takes however many items you hand over, with labels on some.', ai: 'model(**batch) passes input_ids and attention_mask by name in one go.' },
      { term: 'lambda', means: 'A one-line function with no name: lambda r: r[1] returns the second item of r.', everyday: 'A sticky note with one quick instruction instead of a full recipe card.', ai: 'sorted(chunks, key=lambda c: c.score) ranks retrieved chunks.' },
      { term: 'mutable default bug', means: 'A list or dict as a default is created once and shared by every call; use None and make a new one inside.', everyday: 'One shared shopping basket left at the door: every shopper adds to the same one.', ai: 'A cache or history list as a default silently leaks data between requests.' },
    ],
    lines: span(code, '# *args', 'def add(x'),
    facts: [
      { label: 'args', value: '(1, 2)', hint: 'tuple' },
      { label: 'kwargs', value: "{'lr': 0.1}", hint: 'dict' },
      { label: 'Best run', value: 'b · 0.93' },
      { label: 'add_bad(2)', value: '[1, 2]', hot: true },
    ],
    view: () => col(
      codeBox(PY_FN, 'python', 'train.py'),
      row(
        table({ title: 'call → what the function gets', cols: ['call', 'result'], wave: true,
          rows: [['log(1, 2, lr=0.1)', "(1, 2) {'lr': 0.1}"], ['train("mlp", **cfg)', 'lr=0.01, epochs=3'], ['sorted(…, key=lambda r: r[1])', 'b, a, c'],
            ['add_bad(1), add_bad(2)', '[1, 2] [1, 2]'], ['add_ok(1), add_ok(2)', '[1] [2]']],
          rowTone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
        output(OUT_FN, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Decorators',
    title: 'Decorators and type hints: wrap a function, label its types',
    kind: 'Step',
    body: [
      'Functions are values: you can pass one to another function and get a new one back. A <strong>decorator</strong> does exactly that. <code>timed(fn)</code> builds a <code>wrapper</code> that starts a clock, calls the real function, prints how long it took and returns the result. Writing <code>@timed</code> above a <code>def</code> is short for <code>embed = timed(embed)</code>.',
      'The wrapper takes <code>*args, **kwargs</code> so it fits any function, and <code>@wraps(fn)</code> keeps the real name, so <code>embed.__name__</code> still says “embed”. The run took 50 ms, the 0.05 s sleep that stands in for a slow model call.',
      '<strong>Type hints</strong> like <code>texts: list[str]</code> and <code>-&gt; list[int]</code> say what goes in and what comes out. Python does not check them when it runs; they are for you, your editor and tools like mypy (the same idea as TypeScript, which you know). They are stored in <code>__annotations__</code> (last output line).',
    ],
    example: { steps: [
      'Python reads @timed → embed now points at wrapper.',
      'embed(["hi", "hello"]) → wrapper starts the clock → real embed → [2, 5].',
      'wrapper prints “embed took 50 ms”, then returns [2, 5].',
      'embed.__name__ → <strong>embed</strong>, thanks to @wraps.',
    ] },
    note: { title: 'In AI', text: 'You meet decorators daily: @torch.no_grad() turns off gradient tracking, FastAPI’s @app.post("/chat") makes a function an API route, @lru_cache remembers answers, and retry libraries wrap model calls. Pydantic and FastAPI read type hints to check JSON.' },
    plain: [
      { term: 'decorator (@)', means: 'A function that takes a function and returns a wrapped version; @name above a def applies it.', everyday: 'Gift wrap: the present inside is the same, the wrapping adds something around it.', ai: '@torch.no_grad() wraps an evaluation function so it uses less memory.' },
      { term: 'wrapper', means: 'The inner function a decorator returns; it runs extra code before and after calling the real one.', everyday: 'A receptionist who notes the time, then lets you into the meeting.', ai: 'Timing, logging, caching and retrying model calls are all wrappers.' },
      { term: 'type hint', means: 'A label on a parameter or return value saying its type; Python does not enforce it.', everyday: 'A sign on a bin saying “paper only”: helpful, but nobody stops you.', ai: 'FastAPI and Pydantic use hints to check the JSON your API receives.' },
      { term: '__name__', means: 'The name a function was defined with; @wraps copies it onto the wrapper.', everyday: 'The name badge stays on, even under the gift wrap.', ai: 'Logs and error messages show the right function name.' },
    ],
    lines: span(code, '# decorators', 'return [len(t)'),
    facts: [
      { label: 'embed(["hi", "hello"])', value: '[2, 5]' },
      { label: 'Time', value: '50 ms', hint: 'printed by the wrapper' },
      { label: '@timed means', value: 'embed = timed(embed)', hot: true },
      { label: 'Hints', value: 'list[str] → list[int]' },
    ],
    view: () => col(
      row(
        callout('embed(texts)', 'a'),
        arrow('@timed'),
        callout('wrapper: <strong>start clock</strong>', 'b'),
        arrow('call'),
        callout('real embed → [2, 5]', 'a'),
        arrow('back'),
        callout('print time, <strong>return [2, 5]</strong>', 'keep'),
      ),
      row(
        codeBox(PY_DECO, 'python', 'timed.py'),
        arrow('run'),
        output(OUT_DECO, { title: 'Output', tone: (i) => (i === 0 ? 'b' : i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Comprehensions',
    title: 'Comprehensions: a loop in one line',
    kind: 'Step',
    body: [
      'A <strong>list comprehension</strong> builds a new list from an old one in a single line. Read <code>[w.lower() for w in words if w.isalpha()]</code> from the middle: <em>for each w in words</em>, <em>if w is only letters</em>, put <em>w.lower()</em> in the new list.',
      '<code>isalpha()</code> is <code>True</code> only when every character is a letter, so “sat!” (has !) and “42” (digits) are dropped. The original list is not changed.',
      'It does the same work as a four-line <code>for</code> loop with an <code>if</code> and <code>append</code>, like the previous step.',
    ],
    example: { steps: [
      '"The": all letters → keep → lower() → \'the\'.',
      '"sat!": the ! is not a letter → drop.',
      '"42": digits → drop.',
      'Result: <strong>[\'the\', \'cat\', \'on\']</strong>: 3 of 5 words.',
    ] },
    note: { title: 'In AI', text: 'Text cleaning is mostly this: lower-case, drop symbols and numbers, keep real words, before counting or tokenising.' },
    plain: [
      { term: 'list comprehension', means: 'A whole loop written inside [ ]: what to keep, for each item, and an optional if.', everyday: '“Every red apple from the basket, washed”: one sentence, not four steps.', ai: 'Cleaning thousands of texts is often one comprehension over the dataset.' },
      { term: 'if inside a comprehension', means: 'An if at the end of a comprehension skips items that fail the test.', everyday: 'A sieve: only the pieces small enough fall through.', ai: 'Dropping empty or too-short examples before training: [t for t in texts if len(t) > 20].' },
      { term: '.lower() / .isalpha()', means: '.lower() gives the text in small letters; .isalpha() is True only if every character is a letter.', everyday: '“The” and “the” become the same word; “42” is not a word.', ai: 'Lower-casing and dropping symbols make “Cat” and “cat” count as one token.' },
    ],
    lines: span(code, '# comprehensions', "# ['the', 'cat', 'on']"),
    facts: [
      { label: 'words', value: '5' },
      { label: 'Dropped', value: '2', hint: '"sat!", "42"' },
      { label: 'clean', value: "['the', 'cat', 'on']", hot: true },
    ],
    view: () => col(
      codeBox(PY_COMP, 'python', 'clean.py'),
      row(
        table({ title: 'for w in words', cols: ['w'], wave: true, rows: words.map((w) => [q(w)]),
          rowTone: (i) => (isAlpha(words[i]) ? 'keep' : 'drop'),
          check: { head: 'w.isalpha() → w.lower()', cell: (i) => (isAlpha(words[i]) ? `True → '${words[i].toLowerCase()}'` : 'False → dropped'), tone: (i) => (isAlpha(words[i]) ? 'keep' : 'drop') } }),
        arrow('3 kept'),
        cells({ title: 'clean', items: words.filter(isAlpha).map((w) => q(w.toLowerCase())), tone: () => 'keep' }),
        output(OUT_COMP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'References',
    title: 'Names point at objects',
    kind: 'Concept',
    body: [
      'A variable does not hold a list; it <strong>points at</strong> one. <code>b = a</code> does not copy anything. It makes a second name that points at the <strong>same</strong> list object, as the two arrows show.',
      'So <code>b.append(4)</code> changes that one list, and <code>a</code> sees the 4 too. <code>a is b</code> asks “are these the same object?” and answers <code>True</code>.',
      'Lists and dicts can be changed in place (they are <em>mutable</em>). Numbers and strings cannot: “changing” one always makes a new value.',
    ],
    example: { steps: [
      '<code>a = [1, 2, 3]</code>: one list object, name a points at it.',
      '<code>b = a</code>: name b points at the same object. Still one list.',
      '<code>b.append(4)</code>: the one list becomes [1, 2, 3, 4].',
      '<code>print(a)</code> → <strong>[1, 2, 3, 4]</strong>, and <code>a is b</code> → True.',
    ] },
    note: { title: 'Common bug', text: 'Changing a config dict or a batch list inside a function changes the caller’s copy as well. Copy it first if you need the original.' },
    plain: [
      { term: 'object', means: 'An actual value in memory, like one list; names only point at it.', everyday: 'A house; its address can be written on many pieces of paper.', ai: 'A dataset or a model is one big object, often shared by many names in your code.' },
      { term: 'reference', means: 'A name that points at an object. b = a makes a second name for the same object, not a copy.', everyday: 'Two people with keys to one flat: if one moves the sofa, both see it.', ai: 'Passing a batch list to a function passes a reference, so the function can change your list.' },
      { term: 'is', means: 'Checks if two names point at the very same object, not just equal values.', everyday: '“Is your car the same car as mine?”, not “do we have the same model?”', ai: 'Used to check if two variables share one tensor or config before changing it.' },
      { term: 'mutable / immutable', means: 'Mutable values, like lists and dicts, can change in place. Immutable ones, like numbers and strings, can’t.', everyday: 'A whiteboard you can edit vs a printed page you must reprint.', ai: 'Model configs are often dicts, so a change in one place shows up everywhere.' },
    ],
    lines: span(code, '# names point at objects', '# [1, 2, 3, 4]'),
    facts: [
      { label: 'a', value: '[1, 2, 3, 4]', hot: true },
      { label: 'b', value: '[1, 2, 3, 4]' },
      { label: 'a is b', value: 'True', hint: 'one list' },
    ],
    view: () => col(
      refs([{ names: ['a', 'b'], items: [1, 2, 3, 4], label: 'one list object', tone: 'a', cellTone: (i) => (i === 3 ? 'a' : '') }]),
      callout('<code>b.append(4)</code> added the amber 4 to the only list there is, so <code>a</code> shows it too.', 'hot'),
      row(
        codeBox(PY_REF, 'python', 'names.py'),
        arrow('run'),
        output('[1, 2, 3, 4]\nTrue', { title: 'Output', tone: () => 'a' }),
      ),
    ),
  },
  {
    label: 'Copies',
    title: 'A real copy is a separate list',
    kind: 'Step',
    body: [
      '<code>c = a.copy()</code> builds a <strong>new</strong> list object with the same values, and points <code>c</code> at it. Now there are two lists (two dashed boxes).',
      'Changing <code>c</code> leaves <code>a</code> alone: <code>c.append(5)</code> adds 5 only to the new list. <code>a is c</code> is <code>False</code> (two objects), but their first four values are equal, so <code>a == c[:4]</code> is <code>True</code>. <code>is</code> checks identity; <code>==</code> checks values.',
      '<code>copy()</code> copies one level. For a list of lists use <code>copy.deepcopy</code>, which copies the inner lists too.',
    ],
    example: { steps: [
      'Before: a and b → list [1, 2, 3, 4].',
      '<code>c = a.copy()</code> → a second list [1, 2, 3, 4], only c points at it.',
      '<code>c.append(5)</code> → c is [1, 2, 3, 4, 5]; a is still [1, 2, 3, 4].',
      '<code>a is c</code> → False; <code>a == c[:4]</code> → True.',
    ] },
    note: { title: 'In AI', text: 'Keep the original dataset untouched and work on a copy, so you can always compare before and after cleaning.' },
    plain: [
      { term: 'copy()', means: 'Makes a new, separate list with the same values; changing one leaves the other alone.', everyday: 'Photocopying a form: writing on the copy doesn’t change the original.', ai: 'Clean a copy of the dataset so the raw data stays as it was.' },
      { term: 'is vs ==', means: 'is asks “same object?”; == asks “same values?”. Two copies are == but not is.', everyday: 'Two printed copies of one book: same words (==), but two books (not is).', ai: 'Tests compare model outputs with ==, since the values matter, not where they live.' },
      { term: 'shallow vs deep copy', means: 'copy() copies only the outer list; copy.deepcopy copies the lists inside it too.', everyday: 'Copying a folder list vs photocopying every page in every folder.', ai: 'A list of batches or a nested config needs deepcopy to be fully separate.' },
    ],
    lines: span(code, 'c = a.copy()'),
    facts: [
      { label: 'a', value: '[1, 2, 3, 4]' },
      { label: 'c', value: '[1, 2, 3, 4, 5]' },
      { label: 'a is c', value: 'False', hint: 'two lists', hot: true },
      { label: 'a == c[:4]', value: 'True', hint: 'same values' },
    ],
    view: () => row(
      refs([
        { names: ['a', 'b'], items: [1, 2, 3, 4], label: 'list object 1', tone: 'a' },
        { names: ['c'], items: [1, 2, 3, 4, 5], label: 'list object 2 (the copy)', tone: 'keep', cellTone: (i) => (i === 4 ? 'keep' : '') },
      ]),
      codeBox(PY_COPY, 'python', 'copy.py'),
      output(OUT_COPY, { title: 'Output', tone: (i) => (i === 2 ? 'a' : i === 3 ? 'keep' : i === 4 ? 'hot' : '') }),
    ),
  },
  {
    label: 'Files & JSON',
    title: 'Reading a dataset from a file',
    kind: 'Step',
    body: [
      '<code>open("train.jsonl")</code> opens a file; <code>with … as f:</code> closes it again when the block ends, even if something fails. Looping over <code>f</code> gives you <strong>one line at a time</strong>, as a string.',
      'Each line is <strong>JSON</strong>: text that writes a dict. <code>json.loads(line)</code> turns that text into a real Python dict, so you can ask for <code>row["text"]</code>. A file with one JSON object per line is called <strong>JSONL</strong>.',
    ],
    example: { steps: [
      'Line 1 is the text <code>{"text": "great film", "label": 1}</code>.',
      'json.loads → a dict; <code>rows[0]["text"]</code> → great film, <code>rows[0]["label"]</code> → 1.',
      '3 lines → <code>len(rows)</code> = 3.',
      'Labels 1 + 0 + 1 → <strong>2</strong> positive examples.',
    ] },
    note: { title: 'In AI', text: 'JSONL is the usual format for fine-tuning data and for saving model outputs to check later.' },
    plain: [
      { term: 'import', means: 'Loads a ready-made toolbox of code, like json, so you can use its functions.', everyday: 'Taking a cookbook off the shelf before you cook from it.', ai: 'import torch or import numpy starts almost every AI script.' },
      { term: 'with open(...) as f', means: 'Opens a file as f and closes it by itself when the indented block ends, even after an error.', everyday: 'A library book that returns itself when you finish reading.', ai: 'Training data is read from files this way, one line at a time.' },
      { term: 'JSON / json.loads', means: 'JSON is text that writes data like a dict; json.loads turns that text into a real Python dict.', everyday: 'A filled-in form sent as text; loads types it back into a spreadsheet row.', ai: 'Model APIs send and receive JSON; json.loads reads their replies.' },
      { term: 'JSONL', means: 'A file with one JSON object on each line.', everyday: 'A guest book: one guest’s details per line.', ai: 'Fine-tuning datasets are usually JSONL: one example per line.' },
    ],
    lines: span(code, '# files and JSON', 'rows[0]'),
    facts: [
      { label: 'Lines', value: '3' },
      { label: 'rows[0]["text"]', value: '"great film"' },
      { label: 'rows[0]["label"]', value: '1', hot: true },
      { label: 'Positive', value: '2' },
    ],
    view: () => col(
      row(
        output(FILE_JSONL, { title: 'train.jsonl', tone: (i) => (i === 0 ? 'hot' : '') }),
        arrow('json.loads, line by line'),
        table({ title: 'rows', sub: 'list of 3 dicts', cols: ['"text"', '"label"'], lead: (i) => `rows[${i}]`, wave: true,
          rows: [["'great film'", 1], ["'boring'", 0], ["'loved it'", 1]], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      ),
      row(
        codeBox(PY_FILE, 'python', 'load.py'),
        arrow('run'),
        output(OUT_FILE, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Errors',
    title: 'Errors: try, except, retry',
    kind: 'Step',
    body: [
      'When something fails, Python <strong>raises an exception</strong> and stops the program. <code>try:</code> marks code that might fail; <code>except TimeoutError:</code> catches that kind of failure so the program can react instead of crashing.',
      'Here the model API (faked, so it can be run) times out twice. Each time we wait longer (1 s, then 2 s) and try again: this is called <strong>backoff</strong>. The third try works, and <code>break</code> leaves the loop so it does not ask again.',
    ],
    example: { steps: [
      'attempt 0: call fails → except runs → sleep 2⁰ = 1 s.',
      'attempt 1: call fails → sleep 2¹ = 2 s.',
      'attempt 2: call returns "Paris" → print it → break.',
      'Total wait 1 + 2 = <strong>3 s</strong> (the run took 3.08 s).',
    ] },
    note: { title: 'In AI', text: 'Calls to model APIs fail often: timeouts, rate limits. Retrying with a growing wait is standard in every LLM app.' },
    plain: [
      { term: 'exception / raise', means: 'An error signal; raise sends it, and if nothing catches it, the program stops.', everyday: 'A fire alarm: once it goes off, everything stops unless someone handles it.', ai: 'A slow model API raises TimeoutError; a missing key raises KeyError.' },
      { term: 'try / except', means: 'try runs code that might fail; except catches one kind of error and runs its lines instead of crashing.', everyday: 'Try the front door; if it is locked, use the back door.', ai: 'Every LLM app wraps API calls in try / except so one failure doesn’t end the whole job.' },
      { term: 'range(3) / break', means: 'range(3) gives 0, 1, 2; break leaves the loop at once.', everyday: 'Three tries to guess a PIN; stop as soon as one works.', ai: 'Retry up to 3 times, and break as soon as the model replies.' },
      { term: 'backoff', means: 'Waiting longer after each failure before trying again: 1 s, 2 s, 4 s (2 ** attempt).', everyday: 'Calling a busy friend: again after 1 minute, then 2, then 4.', ai: 'Model APIs ask clients to back off when they hit a rate limit.' },
    ],
    lines: span(code, '# errors', 'time.sleep'),
    facts: [
      { label: 'Tries', value: '3' },
      { label: 'Failed', value: '2', hint: 'TimeoutError' },
      { label: 'Waited', value: '3 s', hint: '1 + 2' },
      { label: 'Result', value: '"Paris"', hot: true },
    ],
    view: () => row(
      codeBox(PY_RETRY, 'python', 'retry.py'),
      col(
        table({ title: 'trace', cols: ['attempt', 'call_model()', 'then'], wave: true,
          rows: [[0, 'TimeoutError', 'sleep 1 s'], [1, 'TimeoutError', 'sleep 2 s'], [2, "'Paris'", 'break']],
          rowTone: (i) => (i === 2 ? 'keep' : ''), cellTone: (i, j) => (j === 1 && i < 2 ? 'null' : '') }),
        output(OUT_RETRY, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : 'drop') }),
      ),
    ),
  },
  {
    label: 'Generators',
    title: 'Generators: one batch at a time',
    kind: 'Why it matters',
    body: [
      'A function that uses <code>yield</code> instead of <code>return</code> is a <strong>generator</strong>. Calling it does not run it yet: you get a generator object (see the output). Each time the loop asks for the next value, the function runs until the next <code>yield</code>, hands that value out, and <strong>pauses</strong> there.',
      'Here 10 items come out in batches of 4. <code>range(0, 10, 4)</code> gives the start of each batch: 0, 4, 8. The last slice <code>items[8:12]</code> only has 2 items left, and slicing past the end is fine.',
      'Only one batch exists at a time, so this works the same for 10 items or 10 million.',
    ],
    example: { steps: [
      'i = 0 → yield items[0:4] → [0, 1, 2, 3] (amber).',
      'i = 4 → yield items[4:8] → [4, 5, 6, 7] (blue).',
      'i = 8 → yield items[8:12] → [8, 9] (green): only 2 left.',
      '<code>next(g)</code> asks a new generator for one value → [0, 1, 2, 3].',
    ] },
    note: { title: 'In AI', text: 'A data loader works this way: it streams mini-batches to the model, so a dataset far bigger than memory can still be trained on.' },
    plain: [
      { term: 'generator / yield', means: 'A function that hands out values one at a time; yield gives one value and pauses until asked again.', everyday: 'A ticket machine: it prints the next ticket only when you press.', ai: 'Data loaders yield one batch at a time instead of loading everything.' },
      { term: 'next()', means: 'Asks a generator for its next value; it runs up to the next yield.', everyday: 'Pressing the ticket button once to get one ticket.', ai: 'Calling next(iter(loader)) grabs one batch to check its shape.' },
      { term: 'range(start, stop, step)', means: 'Counts from start up to (not including) stop, jumping by step: range(0, 10, 4) → 0, 4, 8.', everyday: 'Counting fence posts every 4 m along a 10 m fence: at 0, 4 and 8 m.', ai: 'range(0, len(data), batch_size) gives where each batch starts.' },
      { term: 'batch', means: 'A small group of examples handled together; the last one may be smaller.', everyday: 'Baking 10 cookies on a tray that holds 4: trays of 4, 4 and 2.', ai: 'Models train on mini-batches like 32 examples at a time.' },
    ],
    lines: span(code, '# generators', 'print(batch)'),
    facts: [
      { label: 'Items', value: '10' },
      { label: 'Batch size', value: '4' },
      { label: 'Batches', value: '3', hot: true },
      { label: 'Last batch', value: '2 items' },
    ],
    view: () => col(
      row(cells({ title: 'list(range(10))', sub: 'split into batches of 4', items: Array.from({ length: 10 }, (_, i) => i),
        tone: batchTone, gapAfter: [3, 7] })),
      row(
        codeBox(PY_GEN, 'python', 'batches.py'),
        arrow('run'),
        output(OUT_GEN, { title: 'Output', tone: (i) => (i < 3 ? batchTone(i * 4) : i === 3 ? 'hot' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Python',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose output proves it.',
      'The most asked are 2 (mutable versus immutable), 4 (shallow versus deep copy), 5 (the default list bug) and 7 (decorators). For an AI role, also expect 10: why Python is fast enough for AI when the GIL exists.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a value from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Don’t use is to compare numbers or strings. It checks for the same object, not the same value, and can give different answers for equal values. Use ==, and keep is for None.' },
    view: () => row(col(...PY_QA.slice(0, 5)), col(...PY_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise in your own editor before you look at the output. The answers were printed by running the solutions (the last part of the code panel); each runs on its own.',
      'Exercise 4 joins three steps at once: *args and **kwargs, decorators and try / except. Exercise 5 shows why data loaders use generators: the list takes about 8.4 MB, the generator 200 bytes, and both add up to the same total.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Write the code without looking at the solution.',
      'Compare with the output lines for that exercise (they start P1 … P5).',
      'Change one thing and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Make the retry decorator wait 2 ** attempt seconds between tries, like step 13, and take the errors to catch as a parameter: @retry(times=3, on=(TimeoutError, ConnectionError)).' },
    lines: span(code, '# practice', 'print("P5"'),
    view: () => row(
      col(...PY_PRACTICE_CARDS),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 3 || i === 4 ? 'drop' : i === 5 ? 'keep' : i === 6 ? 'hot' : '') })),
    ),
  },
  ],
};
