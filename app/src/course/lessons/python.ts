// 02 · Python: values and types, lists, dicts, if/for, functions,
// comprehensions, names and references, copies, files and JSON, errors,
// generators.
//
// Drawn as flat 2D diagrams: a list is a row of boxes with its index numbers,
// a dict is a key → value table, a loop is a trace table. Every output below
// was printed by Python 3.10 (run, not typed). Only the traceback's file path
// was shortened to "vocab.py" and the generator's memory address to 0x….

import { span } from '../lines';
import type { Lesson } from '../types';
import { arrow, callout, cells, code as codeBox, col, output, refs, row, table, type Tone } from '../views';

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
    print(batch)   # [0, 1, 2, 3]  [4, 5, 6, 7]  [8, 9]`;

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
  ],
};
