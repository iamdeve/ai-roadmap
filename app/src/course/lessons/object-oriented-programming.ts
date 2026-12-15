// 02 · Object-Oriented Programming: classes and objects, __init__ and self,
// methods and state, encapsulation, inheritance, overriding and super(),
// polymorphism and duck typing, abstract base classes, dunder methods,
// composition, dataclasses, class attributes, @classmethod and @staticmethod,
// then ten interview questions and five practice exercises.
//
// Drawn as flat 2D diagrams: a class as a box of attributes and methods,
// objects as boxes of values pointing at their class, inheritance as a tree
// with arrows, trace tables for each call. Every output below was printed by
// Python 3.11 on this Mac (run, not typed). The snippets run as one file, in
// order: steps 6–8 reuse the Model class from step 5. The class tools step and
// the practice ran on Python 3.13.

import type { Lesson } from '../types';
import { code as codeBox, col, cells, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_CLASS = `words = ["hi"]           # an object you know
words.append("there")    # one of its methods
print(type(words).__name__, words)
class Robot:             # your own type
    pass
r1 = Robot()             # object 1
r2 = Robot()             # object 2
r1.name = "R2"
r2.name = "C3"
print(type(r1).__name__, r1.name, r2.name)
print(r1 is r2, isinstance(r2, Robot))`;
const OUT_CLASS = `list ['hi', 'there']
Robot R2 C3
False True`;

const PY_INIT = `class Robot:
    def __init__(self, name, battery=100):
        self.name = name
        self.battery = battery
r1 = Robot("R2")
r2 = Robot("C3", battery=40)
print(r1.name, r1.battery)
print(r2.name, r2.battery)
print(vars(r2))`;
const OUT_INIT = `R2 100
C3 40
{'name': 'C3', 'battery': 40}`;

const PY_METHODS = `class Account:
    def __init__(self, owner):
        self.owner = owner
        self.balance = 0
    def deposit(self, amount):
        self.balance += amount
    def withdraw(self, amount):
        if amount > self.balance:
            return "refused"
        self.balance -= amount
        return "ok"
a = Account("Ana")
b = Account("Ben")
a.deposit(50)
print(a.withdraw(80), a.balance)
print(a.withdraw(30), a.balance)
print(b.owner, b.balance)`;
const OUT_METHODS = `refused 50
ok 20
Ben 0`;

const PY_ENCAP = `class Wallet:
    def __init__(self):
        self._balance = 0    # inside only
    @property
    def balance(self):       # read-only
        return self._balance
    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("must be > 0")
        self._balance += amount
w = Wallet()
w.deposit(50)
print(w.balance)
try:
    w.deposit(-20)
except ValueError as e:
    print("ValueError:", e)
try:
    w.balance = 1_000_000
except AttributeError as e:
    print("AttributeError:", e)
print(w.balance)`;
const OUT_ENCAP = `50
ValueError: must be > 0
AttributeError: property 'balance' of 'Wallet' object has no setter
50`;

const PY_INHERIT = `class Model:
    def __init__(self, name):
        self.name = name
        self.trained = False
    def fit(self, xs, ys):
        self.trained = True
    def describe(self):
        state = "trained" if self.trained else "new"
        return f"{self.name} ({state})"
class MeanModel(Model):   # a child of Model
    pass
m = MeanModel("mean")
print(m.describe())
m.fit([1, 2, 3], [2, 4, 6])
print(m.describe())
print(isinstance(m, Model))
print([c.__name__ for c in MeanModel.__mro__])`;
const OUT_INHERIT = `mean (new)
mean (trained)
True
['MeanModel', 'Model', 'object']`;

const PY_OVERRIDE = `class MeanModel(Model):
    def __init__(self):
        super().__init__("mean")   # parent's setup
        self.mean = None
    def fit(self, xs, ys):         # override
        super().fit(xs, ys)        # parent's part
        self.mean = sum(ys) / len(ys)
    def predict(self, x):
        return self.mean
m = MeanModel()
m.fit([1, 2, 3], [2, 4, 6])
print(m.describe())
print(m.mean, m.predict(10))
print(vars(m))`;
const OUT_OVERRIDE = `mean (trained)
4.0 4.0
{'name': 'mean', 'trained': True, 'mean': 4.0}`;

const PY_POLY = `class LineModel(Model):
    def __init__(self):
        super().__init__("line")
    def fit(self, xs, ys):
        super().fit(xs, ys)
        xy = sum(x * y for x, y in zip(xs, ys))
        self.w = xy / sum(x * x for x in xs)
    def predict(self, x):
        return self.w * x
class Guess:                 # not a Model!
    name = "guess"
    def fit(self, xs, ys):
        pass
    def predict(self, x):
        return 0
xs, ys = [1, 2, 3], [2, 4, 6]
for m in [MeanModel(), LineModel(), Guess()]:
    m.fit(xs, ys)
    print(m.name, m.predict(10))`;
const OUT_POLY = `mean 4.0
line 20.0
guess 0`;

const PY_ABC = `from abc import ABC, abstractmethod
class Predictor(ABC):
    @abstractmethod
    def predict(self, x):
        ...
class Doubler(Predictor):
    def predict(self, x):
        return x * 2
class Forgot(Predictor):
    pass                  # no predict!
print(Doubler().predict(3))
try:
    Forgot()
except TypeError as e:
    print(e)`;
const OUT_ABC = `6
Can't instantiate abstract class Forgot with abstract method predict`;

const PY_DUNDER = `class TextDataset:
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, i):
        return self.texts[i], self.labels[i]
    def __repr__(self):
        return f"TextDataset({len(self)} items)"
ds = TextDataset(["good", "bad", "great"],
                 [1, 0, 1])
print(ds)
print(len(ds), ds[1])
for text, label in ds:
    print(text, label)`;
const OUT_DUNDER = `TextDataset(3 items)
3 ('bad', 0)
good 1
bad 0
great 1`;

const PY_COMPOSE = `class Strip:
    def __call__(self, text):
        return text.strip(" !")
class Lower:
    def __call__(self, text):
        return text.lower()
class Split:
    def __call__(self, text):
        return text.split()
class Pipeline:
    def __init__(self, steps):
        self.steps = steps       # has a list
    def __call__(self, x):
        for step in self.steps:
            x = step(x)
            print(type(step).__name__, repr(x))
        return x
pipe = Pipeline([Strip(), Lower(), Split()])
out = pipe("  Hello AI World!! ")
print(len(pipe.steps), out)`;
const OUT_COMPOSE = `Strip 'Hello AI World'
Lower 'hello ai world'
Split ['hello', 'ai', 'world']
3 ['hello', 'ai', 'world']`;

const PY_DATACLASS = `from dataclasses import dataclass, asdict
@dataclass
class TrainConfig:
    model: str = "small"
    lr: float = 0.001
    epochs: int = 10
a = TrainConfig()
b = TrainConfig(lr=0.01, epochs=3)
print(a)
print(b)
print(a == TrainConfig(), a == b)
print(asdict(b))`;
const OUT_DATACLASS = `TrainConfig(model='small', lr=0.001, epochs=10)
TrainConfig(model='small', lr=0.01, epochs=3)
True False
{'model': 'small', 'lr': 0.01, 'epochs': 3}`;

const PY_TOOLS = `class Model:
    count = 0                          # class attribute: one, shared
    def __init__(self, name, lr):
        self.name, self.lr = name, lr  # instance attributes: one per object
        Model.count += 1

    @classmethod
    def from_config(cls, cfg):         # another way to build one
        return cls(cfg["name"], cfg["lr"])

    @staticmethod
    def valid_lr(lr):                  # a plain helper kept in the class
        return 0 < lr < 1

a = Model("small", 0.01)
b = Model.from_config({"name": "big", "lr": 0.001})
print(Model.count, a.count, b.name, b.lr)
print(Model.valid_lr(0.01), Model.valid_lr(5))

class Bad:
    tags = []                          # one list for every object
x, y = Bad(), Bad()
x.tags.append("gpu")
print(y.tags)`;
const OUT_TOOLS = `2 2 big 0.001
True False
['gpu']`;

// practice solutions (ran with Python 3.13)
const PY_PRACTICE = `# P1: make + and == work on your own class
class Vec:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __add__(self, other):
        return Vec(self.x + other.x, self.y + other.y)
    def __eq__(self, other):
        return (self.x, self.y) == (other.x, other.y)
    def __repr__(self):
        return f"Vec({self.x}, {self.y})"
print("P1", Vec(1, 2) + Vec(3, 4), Vec(1, 2) == Vec(1, 2))

# P2: fix the shared list
class Good:
    def __init__(self):
        self.tags = []                 # a new list for each object
x, y = Good(), Good()
x.tags.append("gpu")
print("P2", x.tags, y.tags)

# P3: an abstract class refuses an unfinished child
from abc import ABC, abstractmethod
class Tool(ABC):
    @abstractmethod
    def run(self, text): ...
class Search(Tool):
    pass                               # forgot run()
try:
    Search()
except TypeError as e:
    print("P3", e)

# P4: which parent wins? the MRO
class A:
    def hi(self): return "A"
class B(A):
    def hi(self): return "B"
class C(A):
    def hi(self): return "C"
class D(B, C):
    pass
print("P4", D().hi(), [k.__name__ for k in D.__mro__])

# P5: a property that checks the value
class Optim:
    def __init__(self, lr):
        self.lr = lr                   # goes through the setter below
    @property
    def lr(self):
        return self._lr
    @lr.setter
    def lr(self, value):
        if not 0 < value < 1:
            raise ValueError(f"lr must be between 0 and 1, got {value}")
        self._lr = value
o = Optim(0.01)
try:
    o.lr = 5
except ValueError as e:
    print("P5", o.lr, e)`;
const OUT_PRACTICE = `P1 Vec(4, 6) True
P2 ['gpu'] []
P3 Can't instantiate abstract class Search without an implementation for abstract method 'run'
P4 B ['D', 'B', 'C', 'A', 'object']
P5 0.01 lr must be between 0 and 1, got 5`;

// ---------------------------------------------------------------- code panel
// The whole lesson as one file; each step lights up its own block.
const parts: [string, string][] = [
  ['# class and object: a blueprint and the things made from it', PY_CLASS],
  ['# __init__ and self: set up each new object', PY_INIT],
  ['# methods: functions that use and change the object', PY_METHODS],
  ['# encapsulation: guard the inside', PY_ENCAP],
  ['# inheritance: a child class gets the parent\'s code', PY_INHERIT],
  ['# override and super(): replace, then reuse the parent', PY_OVERRIDE],
  ['# polymorphism: one call, many classes', PY_POLY],
  ['# abstract base class: a contract children must keep', PY_ABC],
  ['# dunder methods: hook into len(), [], print()', PY_DUNDER],
  ['# composition: an object built from other objects', PY_COMPOSE],
  ['# dataclass: the boilerplate written for you', PY_DATACLASS],
  ['# class tools: class attributes, @classmethod, @staticmethod', PY_TOOLS],
  ['# practice: solutions (each runs on its own)', PY_PRACTICE],
];
const code = parts.map(([h, s]) => `${h}\n${s}`).join('\n\n');
/** Code-panel lines of part k (its comment line and its snippet). */
function block(k: number): number[] {
  let start = 1;
  for (let i = 0; i < k; i += 1) start += parts[i][1].split('\n').length + 2;
  return Array.from({ length: parts[k][1].split('\n').length + 1 }, (_, i) => start + i);
}

// ---------------------------------------------------------------- diagram helpers
/** A class drawn as a box: its attributes (blue) and methods (amber). */
const classBox = (name: string, attrs: string[], methods: string[], sub = 'class') => table({
  title: name, sub, cols: ['kind', 'name'],
  rows: [...attrs.map((a) => ['attribute', a]), ...methods.map((m) => ['method', `${m}()`])],
  cellTone: (i, j) => (j === 0 ? (i < attrs.length ? 'b' : 'a') : ''),
});

/** An object drawn as a box of attribute = value. */
const objBox = (name: string, cls: string, pairs: [string, string][], hot: (i: number) => boolean = () => false) => table({
  title: name, sub: `a ${cls} object`, cols: ['attribute', 'value'], rows: pairs,
  cellTone: (i, j) => (j === 1 && hot(i) ? 'hot' : ''),
});

// ---------------------------------------------------------------- interview and practice
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const OOP_QA = [
  card('1. Class versus object? What is self?', 'A class is the blueprint, an object is one thing built from it (step 1). __init__ sets up each new object, and self is that object, so self.name belongs to it alone (step 2).'),
  card('2. Name the four pillars of OOP.', 'Encapsulation: guard the inside, _name and @property (step 4). Inheritance: a child gets the parent’s code (step 5). Polymorphism: one call, many classes (step 7). Abstraction: show what something does, hide how, as with an abstract base class (step 8).'),
  card('3. What does super() do?', 'It calls the parent’s version of a method, usually in __init__ or an override, so the child adds to the parent instead of copying it (step 6). With several parents it follows the MRO, not just “the” parent.'),
  card('4. Composition or inheritance?', 'Inheritance is “is a”: a classifier is a model. Composition is “has a”: a pipeline has steps (step 10). Prefer composition: parts can be swapped and tested alone, and deep inheritance trees get brittle.'),
  card('5. What is duck typing?', '“If it walks like a duck…”: Python only checks that an object has the method you call, not its class. Any object with __call__ can be a pipeline step (steps 7 and 10). typing.Protocol writes that rule down for type checkers.'),
  card('6. Why use an abstract base class?', 'It is a contract: children must write the abstract methods. A child that forgot predict() cannot even be created; Python raises TypeError (step 8, and run() in practice 3). It catches mistakes early instead of halfway through a run.'),
  card('7. What are dunder methods? Give examples.', 'Methods with double underscores that hook into Python’s syntax: __len__ for len(), __getitem__ for [], __repr__ for printing, __add__ for +, __eq__ for == (step 9, practice 1). A PyTorch Dataset is just __len__ and __getitem__.'),
  card('8. @classmethod versus @staticmethod?', 'A classmethod gets the class (cls) and is used for other constructors like from_config or from_pretrained; a staticmethod gets nothing and is a helper that belongs in the class (step 12). Class attributes are shared by every object; a list there is shared too.'),
  card('9. What is the MRO?', 'The method resolution order: the list Python searches for a method. For class D(B, C) with both under A it is D, B, C, A, object, so B’s hi() wins (practice 4). Python builds it with C3 linearisation, so each class appears once.'),
  card('10. What is SOLID?', 'Five design rules: Single responsibility (one reason to change), Open for extension but closed for change, Liskov (a child works wherever the parent does), Interface segregation (small interfaces), Dependency inversion (depend on abstractions). Example: a model client that takes any Tool by its abstract class.'),
];

const OOP_PRACTICE = [
  card('1. Your own + and ==', 'Write class Vec(x, y) so that Vec(1, 2) + Vec(3, 4) gives Vec(4, 6) and Vec(1, 2) == Vec(1, 2) is True. Which three dunder methods do you need?'),
  card('2. Fix the shared list', 'The Bad class from step 12 shares one tags list. Write Good so each object gets its own list, and show x.tags and y.tags after adding "gpu" to x.'),
  card('3. A contract', 'Write an abstract Tool with an abstract run(text). Make a child Search that forgets run(). What happens when you create Search()?'),
  card('4. The diamond', 'A has hi(); B and C both inherit A and override hi(); D(B, C) adds nothing. What does D().hi() return, and what is D.__mro__?'),
  card('5. A checked setting', 'Write Optim with an lr property whose setter refuses values outside 0 to 1. Set lr to 5 and show the error and the value that stays.'),
  card('6. Say it out loud', 'Explain to a junior developer when you would use inheritance and when composition, with one AI example of each.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '02-object-oriented-programming',
  code,
  factsTitle: 'Facts',
  factsFoot: 'A class is the blueprint; an object is one thing built from it. Everything in Python is an object.',
  steps: [
  {
    label: 'Class & object',
    title: 'Classes and objects: a blueprint and its copies',
    kind: 'Concept',
    body: [
      'You already use objects. A list is an object: it holds data (its items) and has actions you call with a dot, like <code>words.append("there")</code>. The <em>kind</em> of an object is its <strong>type</strong>: <code>list</code>, <code>str</code>, <code>float</code>.',
      'A <strong>class</strong> lets you make your own type. <code>class Robot:</code> describes what a robot is. Calling <code>Robot()</code> builds one <strong>object</strong> (also called an <strong>instance</strong>) of that class. Call it twice and you get two separate objects.',
      'Each object keeps its own values, called <strong>attributes</strong>, reached with a dot: <code>r1.name</code>. Here r1 and r2 are both Robots, but they are not the same robot: <code>r1 is r2</code> is False.',
    ],
    plain: [
      { term: 'class', means: 'A blueprint that says what data and actions a kind of thing has.', everyday: 'A cookie cutter: one shape, used to make many cookies.', ai: 'Every model in scikit-learn is a class, e.g. LinearRegression; every PyTorch model is a class you write.' },
      { term: 'object / instance', means: 'One real thing made from a class, with its own values.', everyday: 'One cookie cut with the cutter. Two cookies, same shape, different sprinkles.', ai: 'model = LinearRegression() makes one object; you can train two of them on different data.' },
      { term: 'attribute', means: 'A named value stored on an object, read with a dot.', everyday: 'A label stuck on one cookie: “flavour: lemon”.', ai: 'After training, a scikit-learn model stores what it learned in attributes such as model.coef_.' },
    ],
    example: { title: 'Two robots from one class', steps: [
      '<code>r1 = Robot()</code> and <code>r2 = Robot()</code> build two objects.',
      'Give each one a name: <code>r1.name = "R2"</code>, <code>r2.name = "C3"</code>.',
      'Same class, different values, different objects: <code>r1 is r2</code> → <strong>False</strong>.',
    ] },
    note: { title: 'In AI', text: 'Almost every AI library is built from classes. You rarely write the big ones, but you make objects from them all day: a model, a tokenizer, a dataset, an optimizer.' },
    lines: block(0),
    facts: [
      { label: 'type(words)', value: 'list' },
      { label: 'type(r1)', value: 'Robot', hot: true },
      { label: 'r1 is r2', value: 'False' },
      { label: 'Objects made', value: '2' },
    ],
    view: () => row(
      col(
        graph({ w: 330, h: 176, title: 'one class, two objects',
          caption: 'Arrows: each object is made from the class.',
          nodes: [
            { id: 'cls', x: 165, y: 40, box: 120, label: 'class Robot', tone: 'b', sub: 'the blueprint', subUp: true },
            { id: 'r1', x: 75, y: 136, box: 130, label: 'r1: name=R2', tone: 'keep', sub: 'object 1' },
            { id: 'r2', x: 255, y: 136, box: 130, label: 'r2: name=C3', tone: 'keep', sub: 'object 2' },
          ],
          edges: [{ from: 'r1', to: 'cls', dir: true }, { from: 'r2', to: 'cls', dir: true }] }),
        table({ title: 'objects you already use', cols: ['object', 'type', 'a method'], wave: true,
          rows: [['["hi"]', 'list', '.append(x)'], ['"hi"', 'str', '.upper()'], ['r1', 'Robot', '(none yet)']],
          rowTone: (i) => (i === 2 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_CLASS, 'python', 'robot.py'),
        output(OUT_CLASS, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: '__init__ & self',
    title: '__init__ and self: set up each new object',
    kind: 'Concept',
    body: [
      'Setting attributes by hand after <code>Robot()</code> is easy to forget. A class can do it for you in a special method named <code>__init__</code> (“init” = initialise). Python runs it <strong>automatically</strong> every time a new object is made.',
      'Its first parameter, <code>self</code>, is <strong>the new object itself</strong>. <code>self.name = name</code> means “store this name on the object being built”. You never pass self; Python fills it in.',
      'The other parameters are what you pass in the brackets: <code>Robot("C3", battery=40)</code>. A default (<code>battery=100</code>) is used when you leave it out, so r1 gets 100.',
    ],
    plain: [
      { term: '__init__', means: 'The setup method Python runs once, right after it makes a new object.', everyday: 'Unboxing a new phone: you set the name and language once, before you use it.', ai: 'model = LogisticRegression(C=0.5) runs __init__, which just stores your settings; in PyTorch, __init__ is where you create the layers.' },
      { term: 'self', means: 'The name a method uses for the object it is working on.', everyday: 'Saying “my” on a form: “my name”, “my battery”. Each robot fills in its own.', ai: 'Inside a PyTorch model you write self.layer1 = ..., so each model object keeps its own layers.' },
    ],
    example: { title: 'What Robot("C3", battery=40) does', steps: [
      'Python makes a new, empty Robot object.',
      'It calls <code>__init__(self, "C3", 40)</code>, with self = that new object.',
      '<code>self.name = "C3"</code>, <code>self.battery = 40</code>. The object is returned and named <strong>r2</strong>.',
    ] },
    note: { title: 'In AI', text: 'scikit-learn’s rule: __init__ only stores the settings you pass (hyperparameters). Nothing is learned until you call fit. That is why making a model object is instant.' },
    lines: block(1),
    facts: [
      { label: 'Runs', value: 'on Robot(...)', hot: true },
      { label: 'self', value: 'the new object' },
      { label: 'r1.battery', value: '100', hint: 'default' },
      { label: 'r2.battery', value: '40' },
    ],
    view: () => row(
      col(
        table({ title: 'trace: r2 = Robot("C3", battery=40)', cols: ['#', 'what happens', 'object now'], wave: true,
          rows: [['1', 'make an empty Robot', '{ }'], ['2', 'call __init__(self, "C3", 40)', '{ }'],
            ['3', 'self.name = "C3"', "{name: 'C3'}"], ['4', 'self.battery = 40', "{name, battery}"], ['5', 'return it, name it r2', 'r2']],
          cellTone: (i, j) => (j === 1 && (i === 2 || i === 3) ? 'keep' : i === 4 && j === 2 ? 'hot' : '') }),
        row(
          objBox('r1', 'Robot', [['name', "'R2'"], ['battery', '100']], (i) => i === 1),
          objBox('r2', 'Robot', [['name', "'C3'"], ['battery', '40']], (i) => i === 1),
        ),
      ),
      col(
        codeBox(PY_INIT, 'python', 'robot.py'),
        output(OUT_INIT, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Methods',
    title: 'Methods: functions that belong to the object',
    kind: 'Concept',
    body: [
      'A <strong>method</strong> is a function written inside a class. It always gets <code>self</code> first, so it can read and change that object’s attributes. You call it with a dot: <code>a.deposit(50)</code>.',
      'The values an object holds right now are its <strong>state</strong>. Methods change the state step by step: Ana’s balance goes 0 → 50 → 50 (the 80 is refused) → 20.',
      'Each object has its own state. Ben’s account was made from the same class but never touched, so his balance is still 0.',
    ],
    plain: [
      { term: 'method', means: 'A function that lives in a class and works on one object (self).', everyday: 'A button on a coffee machine: “make espresso” acts on that machine, using its water and beans.', ai: 'model.fit(X, y) and model.predict(X) are methods; they read and change that one model object.' },
      { term: 'state', means: 'The values stored in an object at this moment.', everyday: 'Your bank balance today: it changes after each deposit or payment.', ai: 'A model’s learned weights are its state: fit changes them, predict only reads them.' },
    ],
    example: { title: 'a.deposit(50) is a shortcut', steps: [
      'Python turns <code>a.deposit(50)</code> into <code>Account.deposit(a, 50)</code>.',
      'So inside the method, <code>self</code> is <strong>a</strong> (Ana’s account), not b.',
      '<code>self.balance += 50</code> → Ana’s balance is 50; Ben’s stays <strong>0</strong>.',
    ] },
    note: { title: 'In AI', text: 'Training is a method that changes state: model.fit(X, y) fills in the model’s weights. A second model object made from the same class stays untrained until you fit it too.' },
    lines: block(2),
    facts: [
      { label: 'withdraw(80)', value: 'refused', hint: 'only 50' },
      { label: 'withdraw(30)', value: 'ok' },
      { label: 'a.balance', value: '20', hot: true },
      { label: 'b.balance', value: '0', hint: 'own state' },
    ],
    view: () => row(
      col(
        classBox('Account', ['owner', 'balance'], ['deposit', 'withdraw']),
        table({ title: 'trace: Ana’s balance', cols: ['call', 'before', 'returns', 'after'], wave: true,
          rows: [['Account("Ana")', '—', '', '0'], ['a.deposit(50)', '0', 'None', '50'], ['a.withdraw(80)', '50', '"refused"', '50'], ['a.withdraw(30)', '50', '"ok"', '20']],
          cellTone: (i, j) => (j === 2 && i === 2 ? 'null' : j === 2 && i === 3 ? 'keep' : j === 3 && i === 3 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_METHODS, 'python', 'account.py'),
        output(OUT_METHODS, { title: 'Output', tone: (i) => (i === 0 ? 'null' : i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Encapsulation',
    title: 'Encapsulation: guard the inside, offer safe doors',
    kind: 'Concept',
    body: [
      '<strong>Encapsulation</strong> means the object looks after its own data. Code outside should use the methods (the safe doors), not reach in and change values directly.',
      'Python’s habit: a name that starts with <code>_</code>, like <code>_balance</code>, means “inside only, please don’t touch”. It is a polite sign, not a lock. <code>@property</code> turns a method into something you read like an attribute, with no way to write it.',
      'So the only way to change the money is <code>deposit</code>, and it checks the amount first. The bad deposit and the direct write both fail, and the balance stays 50.',
    ],
    plain: [
      { term: 'encapsulation', means: 'Keeping an object’s data inside it and changing it only through its own methods.', everyday: 'An ATM: you never open the cash box; you use the buttons, and it checks your request.', ai: 'You change a model through fit, not by editing its weights by hand; libraries hide internals behind _names.' },
      { term: '_name and @property', means: '_name says “private by habit”; @property gives read access without write access.', everyday: 'A shop window: you can look at the price, but only the shop can change it.', ai: 'scikit-learn ends learned values with _ (coef_) and PyTorch hides internals as _parameters; you read them, you don’t set them.' },
    ],
    example: { title: 'Two ways that fail on purpose', steps: [
      '<code>w.deposit(-20)</code>: the check <code>amount &lt;= 0</code> is true → <strong>ValueError</strong>.',
      '<code>w.balance = 1_000_000</code>: balance is a read-only property → <strong>AttributeError</strong>.',
      'Neither touched <code>_balance</code>: it is still <strong>50</strong>.',
    ] },
    note: { title: 'In AI', text: 'Checks at the door catch mistakes early: a dataset class can refuse an empty file, a config can refuse a negative learning rate, before hours of training are wasted.' },
    lines: block(3),
    facts: [
      { label: 'deposit(50)', value: 'ok' },
      { label: 'deposit(-20)', value: 'ValueError' },
      { label: 'balance = …', value: 'AttributeError' },
      { label: 'Balance after', value: '50', hot: true },
    ],
    view: () => row(
      codeBox(PY_ENCAP, 'python', 'wallet.py'),
      col(
        output(OUT_ENCAP, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'null' : 'keep') }),
        table({ title: 'Wallet w', sub: 'inside and the doors', cols: ['part', 'who may use it', 'what it does'], wave: true,
          rows: [['_balance', 'the class only', 'holds the money'], ['balance', 'anyone: read', 'shows _balance'], ['deposit()', 'anyone', 'checks, then adds']],
          cellTone: (i, j) => (j === 0 ? (i === 0 ? 'null' : 'keep') : '') }),
        table({ title: 'what the outside tried', cols: ['call', 'result'], wave: true,
          rows: [['w.deposit(50)', 'ok → 50'], ['w.deposit(-20)', 'ValueError'], ['w.balance = 1_000_000', 'AttributeError']],
          cellTone: (i, j) => (j === 1 ? (i === 0 ? 'keep' : 'null') : '') }),
      ),
    ),
  },
  {
    label: 'Inheritance',
    title: 'Inheritance: a child class gets the parent’s code',
    kind: 'Concept',
    body: [
      '<strong>Inheritance</strong> lets a new class start from an old one. <code>class MeanModel(Model):</code> says “a MeanModel is a Model”. Model is the <strong>parent</strong> (base class); MeanModel is the <strong>child</strong> (subclass).',
      'The child gets every method of the parent for free. MeanModel’s body is just <code>pass</code>, yet <code>m.fit</code> and <code>m.describe</code> work: they come from Model.',
      'When you call <code>m.describe()</code>, Python looks for it in MeanModel first, then Model, then <code>object</code> (the parent of every class). That search order is printed on the last line.',
    ],
    plain: [
      { term: 'inheritance', means: 'Making a new class that starts with all the code of an existing class.', everyday: 'A new car model built on last year’s: same engine and wheels, then a few changes.', ai: 'Every PyTorch model inherits from nn.Module; every scikit-learn model inherits from BaseEstimator, which gives it get_params and set_params.' },
      { term: 'parent / child class', means: 'The parent is the class you build on; the child is the new class.', everyday: '“Vehicle” is the parent; “car” and “bike” are children: each is a vehicle.', ai: 'In class Net(nn.Module), nn.Module is the parent and Net is your child class.' },
    ],
    example: { title: 'Where does m.describe() come from?', steps: [
      'Look in MeanModel: only <code>pass</code>, no describe.',
      'Look in its parent Model: <strong>found</strong>. Run it with self = m.',
      'It reads <code>self.trained</code>: False before fit → “mean (new)”, True after → “mean (trained)”.',
    ] },
    note: { title: 'In AI', text: 'Inheritance is how you plug into a library: you subclass its base class, add your part, and get everything else (saving, moving to GPU, cloning, printing) for free.' },
    lines: block(4),
    facts: [
      { label: 'MeanModel is a', value: 'Model', hot: true },
      { label: 'Lines in child', value: '1', hint: 'pass' },
      { label: 'isinstance(m, Model)', value: 'True' },
      { label: 'Search order', value: '3 classes' },
    ],
    view: () => row(
      col(
        graph({ w: 300, h: 238, title: 'the family tree',
          nodes: [
            { id: 'obj', x: 110, y: 24, box: 90, label: 'object', dim: true },
            { id: 'model', x: 110, y: 96, box: 110, label: 'Model', tone: 'b', sub: 'fit · describe', subRight: true },
            { id: 'mean', x: 110, y: 176, box: 110, label: 'MeanModel', tone: 'a', sub: '(nothing new)' },
            { id: 'm', x: 248, y: 176, box: 56, label: 'm', tone: 'keep' },
          ],
          edges: [{ from: 'model', to: 'obj', dir: true, dim: true }, { from: 'mean', to: 'model', dir: true, label: 'child of', tone: 'a' },
            { from: 'm', to: 'mean', dir: true, dash: true }] }),
        output(OUT_INHERIT, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 1 ? 'keep' : '') }),
      ),
      codeBox(PY_INHERIT, 'python', 'model.py'),
    ),
  },
  {
    label: 'Override & super()',
    title: 'Overriding and super(): replace, then reuse the parent',
    kind: 'Concept',
    body: [
      'A child can write its own version of a parent’s method. That is <strong>overriding</strong>: Python finds the child’s version first, so the child’s wins.',
      'Often you want the parent’s work <em>and</em> a bit more. <code>super()</code> means “my parent class”: <code>super().fit(xs, ys)</code> runs Model’s fit (which sets trained = True), then MeanModel adds its own line that learns the mean.',
      'Same in <code>__init__</code>: <code>super().__init__("mean")</code> lets Model set name and trained, then the child adds <code>mean</code>. The finished object has all three attributes.',
    ],
    plain: [
      { term: 'override', means: 'A child writes a method with the same name as the parent’s, and the child’s one is used.', everyday: 'A family recipe you change: same dish name, your version of the steps.', ai: 'In PyTorch you override forward() to say what your model computes; in scikit-learn each model overrides fit and predict.' },
      { term: 'super()', means: 'A way to call the parent class’s version of a method from inside the child.', everyday: 'Doing the standard recipe first, then adding your own extra spice.', ai: 'Every PyTorch model starts its __init__ with super().__init__(), or nn.Module is never set up and the model breaks.' },
    ],
    example: { title: 'm.fit([1, 2, 3], [2, 4, 6])', steps: [
      'Python finds MeanModel.fit first (the override) and runs it.',
      'Line 1: <code>super().fit(...)</code> runs Model.fit → <code>trained = True</code>.',
      'Line 2: mean = (2 + 4 + 6) / 3 = <strong>4.0</strong>. predict(10) returns 4.0.',
    ] },
    note: { title: 'In AI', text: 'Forgetting super().__init__() in a PyTorch model gives an error the moment you add a layer. It is the most common first bug when writing nn.Module subclasses.' },
    lines: block(5),
    facts: [
      { label: 'm.mean', value: '4.0', hot: true },
      { label: 'm.predict(10)', value: '4.0' },
      { label: 'Attributes', value: '3', hint: '2 from parent' },
      { label: 'describe()', value: 'from Model' },
    ],
    view: () => row(
      col(
        table({ title: 'which code runs', cols: ['method', 'in Model', 'in MeanModel', 'runs'], wave: true,
          rows: [['__init__', 'name, trained', 'super() + mean', 'both'], ['fit', 'trained = True', 'super() + mean', 'both'],
            ['describe', 'yes', '—', 'Model'], ['predict', '—', 'return mean', 'MeanModel']],
          cellTone: (i, j) => (j === 3 ? (i < 2 ? 'hot' : i === 2 ? 'b' : 'a') : j === 2 && i < 2 ? 'a' : '') }),
        objBox('m', 'MeanModel', [['name', "'mean'"], ['trained', 'True'], ['mean', '4.0']], (i) => i === 2),
      ),
      col(
        codeBox(PY_OVERRIDE, 'python', 'model.py'),
        output(OUT_OVERRIDE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Polymorphism',
    title: 'Polymorphism: one call, many kinds of object',
    kind: 'Concept',
    body: [
      '<strong>Polymorphism</strong> (Greek for “many shapes”) means the same call works on different classes, and each answers in its own way. The loop calls <code>m.fit</code> and <code>m.predict(10)</code> and never asks which class m is.',
      'MeanModel always answers the mean, 4.0. LineModel learns a slope w = 2 and answers 2 × 10 = 20.0. Same question, different answers.',
      '<code>Guess</code> is not even a Model, but it has <code>fit</code> and <code>predict</code>, so the loop accepts it. That is <strong>duck typing</strong>: Python only cares that the method is there.',
    ],
    plain: [
      { term: 'polymorphism', means: 'Different classes answer the same method call, each in its own way.', everyday: 'Pressing “play” on a radio, a phone or a TV: one button, three different machines.', ai: 'Every scikit-learn model has fit and predict, so one loop can try LinearRegression, a decision tree and k-NN and compare scores.' },
      { term: 'duck typing', means: 'If an object has the methods you need, you can use it; its class does not matter.', everyday: '“If it walks like a duck and quacks like a duck, it’s a duck.”', ai: 'Anything with __len__ and __getitem__ works as a PyTorch dataset; anything with fit and transform fits in a scikit-learn Pipeline.' },
    ],
    example: { title: 'LineModel on xs = [1, 2, 3], ys = [2, 4, 6]', steps: [
      'Σ x·y = 2 + 8 + 18 = 28. Σ x·x = 1 + 4 + 9 = 14.',
      'w = 28 / 14 = <strong>2.0</strong>.',
      'predict(10) = 2.0 × 10 = <strong>20.0</strong>, as printed.',
    ] },
    note: { title: 'In AI', text: 'This is why you can swap models in one line. Model comparison code, cross-validation and grid search in scikit-learn all rely on every model having the same method names.' },
    lines: block(6),
    facts: [
      { label: 'mean → predict(10)', value: '4.0' },
      { label: 'line → predict(10)', value: '20.0', hot: true },
      { label: 'guess → predict(10)', value: '0' },
      { label: 'Guess is a Model?', value: 'No', hint: 'still works' },
    ],
    view: () => row(
      col(
        graph({ w: 330, h: 196, title: 'one loop, three answers',
          nodes: [
            { id: 'call', x: 60, y: 96, box: 110, label: 'm.predict(10)', tone: 'hot' },
            { id: 'mean', x: 250, y: 26, box: 140, label: 'MeanModel → 4.0', tone: 'b' },
            { id: 'line', x: 250, y: 96, box: 140, label: 'LineModel → 20.0', tone: 'b' },
            { id: 'guess', x: 250, y: 166, box: 140, label: 'Guess → 0', tone: 'a' },
          ],
          edges: [{ from: 'call', to: 'mean', dir: true }, { from: 'call', to: 'line', dir: true }, { from: 'call', to: 'guess', dir: true, tone: 'a' }] }),
        table({ title: 'the three objects', cols: ['class', 'child of Model?', 'predict(10)'], wave: true,
          rows: [['MeanModel', 'yes', '4.0'], ['LineModel', 'yes', '20.0'], ['Guess', 'no (duck)', '0']],
          cellTone: (i, j) => (j === 1 ? (i < 2 ? 'keep' : 'a') : '') }),
        output(OUT_POLY, { title: 'Output', tone: (i) => (i === 2 ? 'a' : 'keep') }),
      ),
      codeBox(PY_POLY, 'python', 'models.py'),
    ),
  },
  {
    label: 'Abstract class',
    title: 'Abstract base classes: a contract for children',
    kind: 'Concept',
    body: [
      'Duck typing trusts you to remember every method. An <strong>abstract base class</strong> (ABC) makes it a rule. It is a parent class that lists methods every child <em>must</em> write, marked with <code>@abstractmethod</code>.',
      'You cannot make an object from the abstract class itself, or from a child that skipped a required method. Python refuses with a <strong>TypeError</strong> as soon as you try, not later in the middle of a run.',
      'Doubler writes <code>predict</code>, so it works: 3 × 2 = 6. Forgot skipped it, so <code>Forgot()</code> fails, and the message names the missing method. <code>Predictor()</code> fails the same way.',
    ],
    plain: [
      { term: 'abstract base class', means: 'A parent class that is never used directly; it lists methods every child must provide.', everyday: 'A job description: “must drive, must speak English”. It is not a person, but anyone hired must fit it.', ai: 'Libraries define bases like this so plug-ins behave: e.g. PyTorch’s Dataset base expects every child to write __getitem__.' },
      { term: '@abstractmethod', means: 'A mark on a method that says “children must write this one”.', everyday: 'A blank on a form marked “required”: the form is not accepted until it is filled.', ai: 'A forgotten required method shows up at once as a clear TypeError instead of a crash hours into training.' },
    ],
    example: { title: 'Forgot()', steps: [
      'Python checks Forgot’s required methods: <code>predict</code>.',
      'Forgot has no predict of its own; the parent’s is abstract.',
      'So no object is made: <strong>TypeError</strong> “Can’t instantiate abstract class Forgot…”.',
    ] },
    note: { title: 'In AI', text: 'When you build a family of models, tokenizers or data loaders, an ABC as the parent documents the shape every member must have and catches a missing method immediately.' },
    lines: block(7),
    facts: [
      { label: 'Doubler().predict(3)', value: '6', hot: true },
      { label: 'Forgot()', value: 'TypeError' },
      { label: 'Predictor()', value: 'TypeError' },
      { label: 'Must write', value: 'predict' },
    ],
    view: () => row(
      col(
        graph({ w: 330, h: 180, title: 'the contract',
          nodes: [
            { id: 'p', x: 165, y: 44, box: 170, label: 'Predictor (ABC)', tone: 'b', sub: 'predict() required', subUp: true },
            { id: 'd', x: 80, y: 142, box: 120, label: 'Doubler', tone: 'keep', sub: 'has predict ✓' },
            { id: 'f', x: 250, y: 142, box: 120, label: 'Forgot', tone: 'null', sub: 'no predict ✗' },
          ],
          edges: [{ from: 'd', to: 'p', dir: true, tone: 'keep' }, { from: 'f', to: 'p', dir: true, tone: 'null' }] }),
        table({ title: 'trying to make objects', cols: ['call', 'result'], wave: true,
          rows: [['Doubler()', 'object made'], ['Forgot()', 'TypeError'], ['Predictor()', 'TypeError']],
          cellTone: (i, j) => (j === 1 ? (i === 0 ? 'keep' : 'null') : '') }),
      ),
      col(
        codeBox(PY_ABC, 'python', 'contract.py'),
        output(OUT_ABC, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'null') }),
      ),
    ),
  },
  {
    label: 'Dunder methods',
    title: 'Dunder methods: make len(), [ ] and print() work',
    kind: 'Concept',
    body: [
      'Methods with two underscores on each side, like <code>__len__</code>, are <strong>dunder</strong> (“double underscore”) methods. You don’t call them by name; Python calls them for you when you use normal syntax.',
      '<code>len(ds)</code> calls <code>ds.__len__()</code>. <code>ds[1]</code> calls <code>ds.__getitem__(1)</code>. <code>print(ds)</code> uses <code>__repr__</code> to get the text. So your own class behaves like a list.',
      'A <code>for</code> loop works too: Python calls <code>__getitem__(0)</code>, <code>(1)</code>, <code>(2)</code>, … and stops when index 3 raises IndexError. Three items, three rows printed.',
    ],
    plain: [
      { term: 'dunder method', means: 'A method named __like_this__ that Python calls for you behind normal syntax.', everyday: 'The light switch: you flip it (len, [ ]), and the wiring behind the wall (the dunder) does the work.', ai: 'A PyTorch Dataset is exactly __len__ + __getitem__; the DataLoader calls them to build batches.' },
      { term: '__len__ / __getitem__', means: 'Answer len(obj) and obj[i].', everyday: 'A photo album: “how many photos?” and “show me photo 2”.', ai: 'The DataLoader asks len(ds) to know how many batches, then ds[i] for each example.' },
      { term: '__repr__', means: 'Returns the text Python shows when you print the object.', everyday: 'A name tag, so you see “TextDataset (3 items)” instead of a memory address.', ai: 'Printing a scikit-learn or PyTorch model shows its settings and layers: that is their __repr__.' },
    ],
    example: { title: 'What ds[1] does', steps: [
      'Python sees the brackets and calls <code>ds.__getitem__(1)</code>.',
      'It returns <code>(self.texts[1], self.labels[1])</code>.',
      'That is <strong>("bad", 0)</strong>, as printed on line 2.',
    ] },
    note: { title: 'In AI', text: 'Write __len__ and __getitem__ and your data works with PyTorch’s DataLoader: shuffling, batching and parallel loading come for free.' },
    lines: block(8),
    facts: [
      { label: 'len(ds)', value: '3', hint: '__len__' },
      { label: 'ds[1]', value: "('bad', 0)", hot: true },
      { label: 'print(ds)', value: '__repr__' },
      { label: 'for loop stops', value: 'at index 3' },
    ],
    view: () => row(
      col(
        cells({ title: 'ds', sub: 'a TextDataset: one box per ds[i]', items: ["('good', 1)", "('bad', 0)", "('great', 1)"],
          tone: (i) => (i === 1 ? 'hot' : '') }),
        table({ title: 'you write → Python calls', cols: ['you write', 'Python calls', 'result'], wave: true,
          rows: [['len(ds)', 'ds.__len__()', '3'], ['ds[1]', 'ds.__getitem__(1)', "('bad', 0)"], ['print(ds)', 'ds.__repr__()', 'TextDataset(3 items)'],
            ['for x in ds', '__getitem__(0), (1), (2)', '3 rows'], ['', '__getitem__(3)', 'IndexError: stop']],
          cellTone: (i, j) => (j === 1 ? 'a' : i === 1 && j === 2 ? 'hot' : i === 4 && j === 2 ? 'null' : '') }),
        output(OUT_DUNDER, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i > 1 ? 'keep' : '') }),
      ),
      codeBox(PY_DUNDER, 'python', 'dataset.py'),
    ),
  },
  {
    label: 'Composition',
    title: 'Composition: build an object from other objects',
    kind: 'Concept',
    body: [
      'Inheritance says a child <strong>is a</strong> parent. <strong>Composition</strong> says an object <strong>has</strong> other objects inside it and uses them. A Pipeline is not a kind of step; it <em>has</em> a list of steps.',
      'Each step here is a tiny class with <code>__call__</code>, another dunder: it lets you call an object like a function, <code>step(x)</code>. The Pipeline is callable too, and passes x through each step in order.',
      'Composition is easy to change: to add or reorder steps you edit a list, no new class needed. A good rule: use inheritance only for a true “is a”; otherwise compose.',
    ],
    plain: [
      { term: 'composition', means: 'Building an object by putting other objects inside it and using them.', everyday: 'A car has an engine, wheels and a radio. It is not a kind of engine.', ai: 'scikit-learn’s Pipeline has a scaler and a model; a PyTorch model has layers stored as attributes.' },
      { term: '__call__', means: 'A dunder that lets you call an object with brackets, like a function.', everyday: 'A vending machine: you “call” it with a coin and it hands back a snack.', ai: 'In PyTorch you write model(x), not model.forward(x): nn.Module’s __call__ runs forward for you, plus hooks.' },
    ],
    example: { title: 'pipe("  Hello AI World!! ")', steps: [
      'Strip removes the spaces and “!” at the ends → “Hello AI World”.',
      'Lower → “hello ai world”.',
      'Split → <strong>[\'hello\', \'ai\', \'world\']</strong>. 3 steps, 3 printed lines.',
    ] },
    note: { title: 'In AI', text: 'Real systems are mostly composition: a RAG app has a retriever, a prompt builder and a model; a training loop has a model, an optimizer and a data loader. Each part can be swapped on its own.' },
    lines: block(9),
    facts: [
      { label: 'Pipeline has', value: '3 steps', hot: true },
      { label: 'Relation', value: 'has a', hint: 'not is a' },
      { label: 'pipe(x)', value: '__call__' },
      { label: 'Words out', value: '3' },
    ],
    view: () => row(
      col(
        graph({ w: 380, h: 150, title: 'Pipeline has three steps',
          nodes: [
            { id: 'pipe', x: 190, y: 26, box: 170, label: 'pipe: Pipeline', tone: 'b' },
            { id: 's', x: 54, y: 120, box: 84, label: 'Strip()', tone: 'keep' },
            { id: 'l', x: 190, y: 120, box: 84, label: 'Lower()', tone: 'keep' },
            { id: 'p', x: 326, y: 120, box: 84, label: 'Split()', tone: 'keep' },
          ],
          edges: [{ from: 'pipe', to: 's', dash: true, label: 'has' }, { from: 'pipe', to: 'l', dash: true }, { from: 'pipe', to: 'p', dash: true },
            { from: 's', to: 'l', dir: true, tone: 'hot' }, { from: 'l', to: 'p', dir: true, tone: 'hot' }] }),
        table({ title: 'trace: x after each step', cols: ['step', 'x'], wave: true,
          rows: [['input', "'  Hello AI World!! '"], ['Strip', "'Hello AI World'"], ['Lower', "'hello ai world'"], ['Split', "['hello', 'ai', 'world']"]],
          cellTone: (i, j) => (i === 3 && j === 1 ? 'keep' : '') }),
        output(OUT_COMPOSE, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') }),
      ),
      codeBox(PY_COMPOSE, 'python', 'pipeline.py'),
    ),
  },
  {
    label: 'Dataclasses',
    title: 'Dataclasses: a class for data, written for you',
    kind: 'Concept',
    body: [
      'Many classes only hold data: a training config, one row of results. For those, writing <code>__init__</code>, <code>__repr__</code> and <code>__eq__</code> by hand is boring. The <code>@dataclass</code> decorator writes them for you.',
      'You list the fields with a type and a default: <code>lr: float = 0.001</code>. Then <code>TrainConfig(lr=0.01, epochs=3)</code> works, printing shows every field, and <code>==</code> compares field by field.',
      'That is why <code>a == TrainConfig()</code> is True (same values) while <code>a == b</code> is False. <code>asdict(b)</code> turns it into a plain dict, ready to save as JSON next to your results.',
    ],
    plain: [
      { term: 'dataclass', means: 'A class for holding data, where Python writes __init__, __repr__ and __eq__ from the field list.', everyday: 'A printed form with labelled blanks and pre-filled defaults: you only fill in what is different.', ai: 'Training configs and experiment settings are often dataclasses (Hugging Face’s TrainingArguments is one), so every run’s settings are clear and saveable.' },
      { term: 'decorator (@)', means: 'A line starting with @ above a class or function that adds behaviour to it.', everyday: 'A stamp on a letter: “express”. Same letter, extra handling.', ai: '@dataclass, @property and @abstractmethod from this lesson; @torch.no_grad() in PyTorch.' },
    ],
    example: { title: 'TrainConfig(lr=0.01, epochs=3)', steps: [
      'The written-for-you <code>__init__</code> sets model = "small" (default), lr = 0.01, epochs = 3.',
      'Its <code>__repr__</code> prints <code>TrainConfig(model=\'small\', lr=0.01, epochs=3)</code>.',
      'Its <code>__eq__</code> compares fields: lr 0.01 ≠ 0.001, so a == b is <strong>False</strong>.',
    ] },
    note: { title: 'In AI', text: 'Keep every setting of a run in one config object and save asdict(config) with the results. Months later you can see exactly which learning rate gave which score.' },
    lines: block(10),
    facts: [
      { label: 'Written for you', value: '__init__, __repr__, __eq__', hot: true },
      { label: 'Fields', value: '3' },
      { label: 'a == TrainConfig()', value: 'True' },
      { label: 'a == b', value: 'False' },
    ],
    view: () => row(
      col(
        table({ title: 'TrainConfig', sub: 'fields', cols: ['field', 'type', 'a', 'b'], wave: true,
          rows: [['model', 'str', "'small'", "'small'"], ['lr', 'float', '0.001', '0.01'], ['epochs', 'int', '10', '3']],
          cellTone: (i, j) => (j === 3 && i > 0 ? 'hot' : j === 1 ? 'b' : '') }),
        table({ title: '@dataclass writes', cols: ['method', 'so you can'], wave: true,
          rows: [['__init__', 'TrainConfig(lr=0.01)'], ['__repr__', 'print(a) shows fields'], ['__eq__', 'a == b by values']],
          cellTone: (_i, j) => (j === 0 ? 'a' : '') }),
      ),
      col(
        codeBox(PY_DATACLASS, 'python', 'config.py'),
        output(OUT_DATACLASS, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Class tools',
    title: 'Class attributes, @classmethod and @staticmethod',
    kind: 'Step',
    body: [
      'An attribute set on <code>self</code> in <code>__init__</code> belongs to <strong>one object</strong>. An attribute written in the class body, like <code>count = 0</code>, is a <strong>class attribute</strong>: one value, shared by the class and every object. After two models, <code>Model.count</code> and <code>a.count</code> both read 2.',
      'A normal method gets the object as <code>self</code>. A <code>@classmethod</code> gets the <strong>class</strong> as <code>cls</code>, which makes it the usual way to offer a second constructor: <code>Model.from_config(cfg)</code> builds a model from a dict. A <code>@staticmethod</code> gets neither; it is a plain function kept in the class because it belongs there, like <code>valid_lr</code>.',
      'The trap: a <strong>mutable</strong> class attribute, like <code>tags = []</code>, is one list for every object. Adding “gpu” to x shows up in y too. Make per-object lists in <code>__init__</code> (practice 2). It is the class version of the default-list bug from the Python lesson.',
    ],
    example: { steps: [
      'Model("small", 0.01) → count 1. Model.from_config({…}) calls cls("big", 0.001) → count 2.',
      'Model.count and a.count both read the shared value: <strong>2</strong>.',
      'Model.valid_lr(0.01) → True, valid_lr(5) → False: no object needed.',
      'x.tags.append("gpu") → y.tags is <strong>[\'gpu\']</strong> too: one shared list.',
    ] },
    note: { title: 'In AI', text: 'You call class methods all the time: AutoModel.from_pretrained("…") and pd.DataFrame.from_dict(…) are both @classmethod constructors that build an object from a name or a dict.' },
    plain: [
      { term: 'class attribute', means: 'A value stored on the class itself, shared by every object made from it.', everyday: 'The office wall clock: everyone reads the same one.', ai: 'A shared counter or a default setting for every model of a class.' },
      { term: 'instance attribute', means: 'A value stored on one object, set with self.name in __init__.', everyday: 'Each person’s own wristwatch.', ai: 'Each model’s own name, weights and learning rate.' },
      { term: '@classmethod', means: 'A method that receives the class (cls), often used as another way to build an object.', everyday: 'Ordering a cake “from the catalogue, number 12” instead of listing every ingredient.', ai: 'AutoModel.from_pretrained("bert-base-uncased") builds a model from a saved name.' },
      { term: '@staticmethod', means: 'A function inside a class that gets neither self nor cls.', everyday: 'A ruler kept in the toolbox: it belongs there, but it does not need the toolbox to work.', ai: 'Small checks or conversions that belong with a class.' },
    ],
    lines: block(11),
    facts: [
      { label: 'Model.count', value: '2', hint: 'shared' },
      { label: 'from_config', value: '@classmethod' },
      { label: 'valid_lr(5)', value: 'False' },
      { label: 'y.tags', value: "['gpu']", hint: 'shared list', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'which method gets what', cols: ['kind', 'first argument', 'use it for'], wave: true,
          rows: [['normal method', 'self (the object)', 'work on one object'], ['@classmethod', 'cls (the class)', 'another constructor'], ['@staticmethod', 'nothing', 'a helper that belongs here']],
          cellTone: (_i, j) => (j === 0 ? 'a' : '') }),
        table({ title: 'where the value lives', cols: ['attribute', 'lives on', 'shared?'], wave: true,
          rows: [['count = 0', 'the class', 'yes'], ['self.name', 'each object', 'no'], ['tags = []', 'the class', 'yes: the trap']],
          rowTone: (i) => (i === 2 ? 'drop' : '') }),
      ),
      col(
        codeBox(PY_TOOLS, 'python', 'tools.py'),
        output(OUT_TOOLS, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about object-oriented programming',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise whose output proves it.',
      'The most asked are 2 (the four pillars), 4 (composition or inheritance) and 7 (dunder methods). For AI roles, link each answer to a library you use: PyTorch’s nn.Module (inheritance), Dataset (dunders), from_pretrained (classmethod).',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from this lesson’s output.',
      'Say when you would use it in real code.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Don’t answer “encapsulation means private variables”. Python has no real private; _name is a habit. Say: encapsulation keeps the inside behind a small set of methods, so it can change without breaking callers.' },
    view: () => row(col(...OOP_QA.slice(0, 5)), col(...OOP_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Write each one before you look at the answer. The answers were printed by running the solutions (the last part of the code panel); each runs on its own.',
      'Exercise 1 is how PyTorch tensors make + work, exercise 3 is how a framework forces every tool or model to have the same method, and exercise 5 is how libraries check settings the moment you set them.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Write the class without looking at the solution.',
      'Compare with the output line for that exercise (they start P1 … P5).',
      'Break it on purpose (remove a method, swap the parents) and predict the error.',
    ] },
    note: { title: 'Stretch', text: 'Turn Vec into a @dataclass(frozen=True) and add __mul__ for a number. What do you get for free, and why can a frozen Vec now be a dict key?' },
    lines: block(12),
    view: () => row(
      col(...OOP_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  ],
};
