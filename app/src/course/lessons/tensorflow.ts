// 06 · TensorFlow and Keras: the other big framework, learned by comparing
// it with PyTorch. Tensors and Variables, GradientTape, Keras Sequential
// models with compile / fit / evaluate / predict, the functional API with a
// residual and two outputs, tf.data pipelines, a custom training loop and
// what tf.function buys, callbacks (early stopping, checkpoints), the
// retracing trap, saving (.keras, weights, SavedModel for serving), and the
// same model side by side in both frameworks.
//
// Drawn as flat 2D diagrams: the tf.data pipeline as a graph and comparison
// tables. Every output below was printed by Python 3.13 with TensorFlow
// 2.22.0 and Keras 3.16.0 on a 4-core CPU (run, not typed; timings vary from
// machine to machine). The snippets ran one after another in one Python
// session, so later ones reuse tf, keras, layers, the digits data, make_mlp,
// model and train_ds.
//
// Added in December 2026 after a gap check: a toolkit step (TextVectorization,
// Normalization, StringLookup, Embedding, BatchNormalization, class_weight and
// TFLite conversion) and practice 6 to 8, run with TensorFlow 2.22 and Keras 3.16.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_TENSORS = String.raw`import os, time, tempfile
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf, keras
from keras import layers
a = tf.constant([[1., 2., 3.], [4., 5., 6.]])
print("shape", a.shape, "dtype", a.dtype.name, "device", a.device.split(":")[-2] + ":" + a.device.split(":")[-1])
print("a @ a.T:", tf.matmul(a, a, transpose_b=True).numpy().tolist())
print("int dtype:", tf.constant([1, 2]).dtype.name, " numpy back:", type(a.numpy()).__name__)
try:
    a[0, 0].assign(9.)
except Exception as e:
    print("constants are immutable:", type(e).__name__)
v = tf.Variable([1., 2., 3.])
v.assign_add([1., 1., 1.])
print("Variable after assign_add:", v.numpy().tolist())
print("reshape:", tf.reshape(a, (3, 2)).shape, " broadcasting:", (a + tf.constant([10., 20., 30.])).numpy()[0].tolist())
print("eager by default:", tf.executing_eagerly(), " Keras backend:", keras.backend.backend())`;
const OUT_TENSORS = String.raw`shape (2, 3) dtype float32 device CPU:0
a @ a.T: [[14.0, 32.0], [32.0, 77.0]]
int dtype: int32  numpy back: ndarray
constants are immutable: AttributeError
Variable after assign_add: [2.0, 3.0, 4.0]
reshape: (3, 2)  broadcasting: [11.0, 22.0, 33.0]
eager by default: True  Keras backend: tensorflow`;
const PY_TAPE = String.raw`w = tf.Variable(3.0)
x = tf.constant(2.0)
with tf.GradientTape() as tape:
    y = (w * x + 1) ** 2
print("y =", y.numpy(), " dy/dw =", tape.gradient(y, w).numpy())
try:
    tape.gradient(y, w)
except RuntimeError as e:
    print("second call:", str(e)[:48] + "...")
with tf.GradientTape(persistent=True) as tape:
    y = (w * x + 1) ** 2
    z = w ** 3
print("persistent tape:", tape.gradient(y, w).numpy(), tape.gradient(z, w).numpy())
del tape
c = tf.constant(3.0)
with tf.GradientTape() as tape:
    tape.watch(c)                    # constants are not watched unless asked
    y = c ** 2
print("watched constant:", tape.gradient(y, c).numpy())`;
const OUT_TAPE = String.raw`y = 49.0  dy/dw = 28.0
second call: A non-persistent GradientTape can only be used t...
persistent tape: 28.0 27.0
watched constant: 6.0`;
const PY_SEQ = String.raw`from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype("float32")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
def make_mlp():
    return keras.Sequential([keras.Input(shape=(64,)),
                             layers.Dense(32, activation="relu"),
                             layers.Dropout(0.2),
                             layers.Dense(10)])           # logits, no softmax
keras.utils.set_random_seed(0)
model = make_mlp()
print("parameters:", model.count_params())
for l in model.layers:
    print(f"  {l.name:10} out {str(l.output.shape):10} params {l.count_params()}")
model.compile(optimizer=keras.optimizers.Adam(1e-2),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
print("compiled with loss:", type(model.loss).__name__)`;
const OUT_SEQ = String.raw`parameters: 2410
  dense      out (None, 32) params 2080
  dropout    out (None, 32) params 0
  dense_1    out (None, 10) params 330
compiled with loss: SparseCategoricalCrossentropy`;
const PY_FIT = String.raw`hist = model.fit(Xtr, ytr, epochs=15, batch_size=64, validation_split=0.2, verbose=0)
h = hist.history
for e in (0, 4, 14):
    print(f"epoch {e + 1:2}  loss {h['loss'][e]:.3f}  val acc {h['val_accuracy'][e]:.3f}")
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"test loss {loss:.3f}  test acc {acc:.3f}")
logits = model.predict(Xte[:3], verbose=0)
print("predict gives logits:", logits.shape, " classes:", logits.argmax(1).tolist(), " true:", yte[:3].tolist())
print("probabilities sum to 1 after softmax:", np.round(tf.nn.softmax(logits).numpy().sum(1), 3).tolist())`;
const OUT_FIT = String.raw`epoch  1  loss 1.934  val acc 0.704
epoch  5  loss 0.366  val acc 0.941
epoch 15  loss 0.133  val acc 0.959
test loss 0.136  test acc 0.960
predict gives logits: (3, 10)  classes: [2, 0, 4]  true: [2, 0, 4]
probabilities sum to 1 after softmax: [1.0, 1.0, 1.0]`;
const PY_FUNC = String.raw`inp = keras.Input(shape=(64,), name="pixels")
h1 = layers.Dense(32, activation="relu")(inp)
h2 = layers.Dense(32, activation="relu")(h1)
res = layers.Add()([h1, h2])                    # a residual connection
digit = layers.Dense(10, name="digit")(res)
is_even = layers.Dense(1, name="even")(res)     # a second output
fmodel = keras.Model(inp, [digit, is_even])
print("functional model params:", fmodel.count_params(), "=", 64*32+32, "+", 32*32+32, "+", 32*10+10, "+", 32+1)
fmodel.compile(optimizer=keras.optimizers.Adam(1e-2),
               loss=[keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                     keras.losses.BinaryCrossentropy(from_logits=True)])
keras.utils.set_random_seed(0)
fmodel.fit(Xtr, [ytr, (ytr % 2 == 0).astype("float32")], epochs=15, batch_size=64, verbose=0)
d, e = fmodel.predict(Xte, verbose=0)
print(f"digit acc {(d.argmax(1) == yte).mean():.3f}  even/odd acc {((e[:, 0] > 0) == (yte % 2 == 0)).mean():.3f}")`;
const OUT_FUNC = String.raw`functional model params: 3499 = 2080 + 1056 + 330 + 33
digit acc 0.969  even/odd acc 0.967`;
const PY_DATA = String.raw`train_ds = (tf.data.Dataset.from_tensor_slices((Xtr, ytr))
            .shuffle(len(Xtr), seed=0)
            .batch(64)
            .prefetch(tf.data.AUTOTUNE))
test_ds = tf.data.Dataset.from_tensor_slices((Xte, yte)).batch(256)
xb, yb = next(iter(train_ds))
print("batches per epoch:", len(train_ds), " one batch:", xb.shape, yb.dtype.name)
noisy = train_ds.map(lambda x, y: (x + tf.random.normal(tf.shape(x), stddev=0.05), y))
print("map keeps the shape:", next(iter(noisy))[0].shape)
keras.utils.set_random_seed(0)
m6 = make_mlp(); m6.compile(optimizer=keras.optimizers.Adam(1e-2),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
m6.fit(train_ds, epochs=15, verbose=0)
print("trained from tf.data, test acc:", round(m6.evaluate(test_ds, verbose=0)[1], 3))`;
const OUT_DATA = String.raw`batches per epoch: 22  one batch: (64, 64) int64
map keeps the shape: (64, 64)
trained from tf.data, test acc: 0.971`;
const PY_LOOP = String.raw`keras.utils.set_random_seed(0)
m7 = make_mlp()
opt7 = keras.optimizers.Adam(1e-2)
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
def train_step(xb, yb):
    with tf.GradientTape() as tape:
        logits = m7(xb, training=True)          # 1. forward (dropout on)
        loss = loss_fn(yb, logits)              # 2. loss (targets first!)
    grads = tape.gradient(loss, m7.trainable_variables)          # 3. gradients
    opt7.apply_gradients(zip(grads, m7.trainable_variables))     # 4. update
    return loss
fast_step = tf.function(train_step)             # same code, compiled to a graph
for name, step in (("eager", train_step), ("tf.function", fast_step)):
    step(*next(iter(train_ds)))                  # warm up (tracing)
    t = time.perf_counter()
    for _ in range(3):
        for xb, yb in train_ds:
            step(xb, yb)
    print(f"{name:12} {(time.perf_counter() - t) / 3 * 1000:6.1f} ms per epoch")
for epoch in range(9):
    for xb, yb in train_ds:
        fast_step(xb, yb)
pred = m7(Xte, training=False).numpy().argmax(1)
print("custom loop, 15 epochs, test acc:", round((pred == yte).mean(), 3))`;
const OUT_LOOP = String.raw`eager         313.2 ms per epoch
tf.function    69.1 ms per epoch
custom loop, 15 epochs, test acc: 0.967`;
const PY_CB = String.raw`ckpt = os.path.join(tempfile.mkdtemp(), "best.keras")
keras.utils.set_random_seed(0)
m8 = keras.Sequential([keras.Input(shape=(64,)), layers.Dense(256, activation="relu"),
                       layers.Dense(256, activation="relu"), layers.Dense(10)])
m8.compile(optimizer=keras.optimizers.Adam(1e-2),
           loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
       keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)]
h8 = m8.fit(Xtr, ytr, epochs=100, batch_size=64, validation_split=0.2, callbacks=cbs, verbose=0).history
best = int(np.argmin(h8["val_loss"]))
print("ran", len(h8["loss"]), "of 100 epochs; best epoch", best + 1,
      f"val loss {h8['val_loss'][best]:.3f}, last {h8['val_loss'][-1]:.3f}")
print("test acc with restored best weights:", round(m8.evaluate(Xte, yte, verbose=0)[1], 3))
print("best checkpoint saved:", os.path.exists(ckpt))`;
const OUT_CB = String.raw`ran 14 of 100 epochs; best epoch 9 val loss 0.137, last 0.261
test acc with restored best weights: 0.967
best checkpoint saved: True`;
const PY_TRACE = String.raw`traces = []
@tf.function
def scale(x, k):
    traces.append(1)                 # Python code runs only while tracing
    return x * k
for k in range(5):
    scale(tf.constant(1.0), k)       # a new Python int each time
print("Python ints 0..4  -> traced", len(traces), "times")
traces.clear()
for k in range(5):
    scale(tf.constant(1.0), tf.constant(float(k)))
print("tensors 0..4      -> traced", len(traces), "time(s)")
@tf.function
def show(x):
    print("  Python print: runs while tracing only")   # use tf.print for every call
    return x
show(tf.constant(1)); show(tf.constant(2))
print("called show twice; the Python print above ran once")
print("graph of scale has", len(scale.get_concrete_function(tf.constant(1.0), tf.constant(2.0)).graph.get_operations()), "ops")`;
const OUT_TRACE = String.raw`Python ints 0..4  -> traced 5 times
tensors 0..4      -> traced 1 time(s)
  Python print: runs while tracing only
called show twice; the Python print above ran once
graph of scale has 4 ops`;
const PY_SAVE = String.raw`d10 = tempfile.mkdtemp()
p_keras = os.path.join(d10, "digits.keras")
model.save(p_keras)
loaded = keras.models.load_model(p_keras)
same = np.allclose(loaded.predict(Xte, verbose=0), model.predict(Xte, verbose=0))
print(".keras file:", round(os.path.getsize(p_keras) / 1024, 1), "KB  same predictions:", same)
print("optimizer restored too:", type(loaded.optimizer).__name__, " test acc:", round(loaded.evaluate(Xte, yte, verbose=0)[1], 3))
p_w = os.path.join(d10, "digits.weights.h5")
model.save_weights(p_w)
fresh = make_mlp()
print("fresh model acc:", round(float((fresh.predict(Xte, verbose=0).argmax(1) == yte).mean()), 3), end="  ")
fresh.load_weights(p_w)
print("after load_weights:", round(float((fresh.predict(Xte, verbose=0).argmax(1) == yte).mean()), 3))
p_sm = os.path.join(d10, "serving")
model.export(p_sm, verbose=False)               # SavedModel for TF Serving / LiteRT
served = tf.saved_model.load(p_sm)
print("SavedModel serves:", np.allclose(served.serve(Xte[:5]).numpy(), model.predict(Xte[:5], verbose=0), atol=1e-5))`;
const OUT_SAVE = String.raw`.keras file: 51.1 KB  same predictions: True
optimizer restored too: Adam  test acc: 0.96
fresh model acc: 0.109  after load_weights: 0.96
SavedModel serves: True`;
const PY_VS = String.raw`import torch, torch.nn as nn
pt = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 10))
print("same MLP  PyTorch:", sum(p.numel() for p in pt.parameters()), " Keras:", make_mlp().count_params())
print("weight shape  PyTorch Linear:", tuple(pt[0].weight.shape), " Keras Dense:", tuple(make_mlp().layers[0].kernel.shape))
img_tf = tf.zeros((8, 32, 32, 3))                         # channels last
print("Keras Conv2D out:", layers.Conv2D(16, 3, padding="same")(img_tf).shape)
img_pt = torch.zeros(8, 3, 32, 32)                        # channels first
print("PyTorch Conv2d out:", tuple(nn.Conv2d(3, 16, 3, padding=1)(img_pt).shape))
keras_logits = tf.constant([[2.0, 0.5, -1.0]])
print("same loss  Keras:", round(float(keras.losses.SparseCategoricalCrossentropy(from_logits=True)(tf.constant([0]), keras_logits)), 3),
      " PyTorch:", round(nn.functional.cross_entropy(torch.tensor([[2.0, 0.5, -1.0]]), torch.tensor([0])).item(), 3))`;
const OUT_VS = String.raw`same MLP  PyTorch: 2410  Keras: 2410
weight shape  PyTorch Linear: (32, 64)  Keras Dense: (64, 32)
Keras Conv2D out: (8, 32, 32, 16)
PyTorch Conv2d out: (8, 16, 32, 32)
same loss  Keras: 0.241  PyTorch: 0.241`;
const TK_PY_PRACTICE = String.raw`import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, keras
from keras import layers
# P1. GradientTape, and a persistent tape
x = tf.Variable(2.0)
with tf.GradientTape() as t:
    y = x ** 3 + 2 * x
v = tf.Variable(3.0)
with tf.GradientTape(persistent=True) as t2:
    a, b = v ** 2, v ** 3
print("P1", t.gradient(y, x).numpy(), t2.gradient(a, v).numpy(), t2.gradient(b, v).numpy())
# P2. parameters and shapes
mlp = keras.Sequential([keras.Input(shape=(784,)), layers.Dense(128), layers.Dense(64), layers.Dense(10)])
conv = layers.Conv2D(32, 3)
out = conv(tf.zeros((1, 28, 28, 1)))
print("P2", mlp.count_params(), conv.count_params(), tuple(out.shape))
# P3. batches with and without drop_remainder
ds = tf.data.Dataset.range(1000)
print("P3", len(ds.batch(64)), len(ds.batch(64, drop_remainder=True)))
# P4. how many traces?
n = []
@tf.function
def f(x, k):
    n.append(1)
    return x * k
for k in (1.0, 2.0, 1.0):
    f(tf.constant(1.0), k)
print("P4", len(n))
# P5. sparse labels vs one-hot labels
logits = tf.constant([[1.0, 2.0, 0.0]])
sparse = keras.losses.SparseCategoricalCrossentropy(from_logits=True)(tf.constant([1]), logits)
onehot = keras.losses.CategoricalCrossentropy(from_logits=True)(tf.constant([[0.0, 1.0, 0.0]]), logits)
print("P5", round(float(sparse), 3), round(float(onehot), 3))
# P6. Normalization adapted on [2, 4, 6, 8]: what does it give for 6 and 10?
n = layers.Normalization(); n.adapt(tf.constant([[2.0], [4.0], [6.0], [8.0]]))
print("P6", [round(float(v), 3) for v in n(tf.constant([[6.0], [10.0]])).numpy().ravel()])
# P7. parameters of Embedding(input_dim=20000, output_dim=64)
e = keras.Sequential([keras.Input(shape=(10,)), layers.Embedding(20000, 64)])
print("P7", e.count_params())
# P8. class weights for 900 negatives and 100 positives, so both classes count equally
print("P8", {0: round(1000 / (2 * 900), 3), 1: round(1000 / (2 * 100), 3)})`;
const TK_OUT_PRACTICE = String.raw`P1 14.0 6.0 27.0
P2 109386 320 (1, 26, 26, 32)
P3 16 15
P4 2
P5 0.408 0.408
P6 [0.447, 2.236]
P7 1280000
P8 {0: 0.556, 1: 5.0}`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_PREP = String.raw`import io, contextlib, numpy as np, tensorflow as tf, keras
from keras import layers
keras.utils.set_random_seed(0)
texts = np.array(["refund not received", "app crashes on login", "how do I export data", "charged twice", "crash when uploading"])
y = np.array([0, 1, 2, 0, 1])                       # billing, bug, question
vec = layers.TextVectorization(max_tokens=50, output_sequence_length=5)
vec.adapt(texts)                                     # learn the vocabulary from the data
print([str(w) for w in vec.get_vocabulary()[:6]], vec(["app crashes twice"]).numpy().tolist())
norm = layers.Normalization(); norm.adapt(np.array([[10.0], [20.0], [30.0]]))
print([round(float(v), 2) for v in norm(np.array([[20.0], [40.0]])).numpy().ravel()])   # (x - mean) / std learned by adapt
plan = layers.StringLookup(output_mode="one_hot"); plan.adapt(np.array(["free", "pro", "free"]))
print([str(w) for w in plan.get_vocabulary()], plan(np.array(["pro", "team"])).numpy().astype(int).tolist())   # unseen "team" -> [UNK]
model = keras.Sequential([
    keras.Input(shape=(1,), dtype="string"), vec,
    layers.Embedding(input_dim=50, output_dim=8),   # token id -> learned vector
    layers.GlobalAveragePooling1D(),
    layers.Dense(16), layers.BatchNormalization(), layers.Activation("relu"),
    layers.Dense(3, activation="softmax")])
model.compile(optimizer=keras.optimizers.Adam(0.01), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
X = tf.constant(texts)[:, None]
hist = model.fit(X, y, epochs=60, verbose=0, class_weight={0: 1.0, 1: 1.0, 2: 2.0})   # the rare class counts double
print(model.count_params(), round(hist.history["loss"][0], 3), round(hist.history["loss"][-1], 3))
print(model.predict(tf.constant([["app crashes again"]]), verbose=0).argmax(axis=1).tolist())
dense = keras.Sequential([keras.Input(shape=(64,)), layers.Dense(256, activation="relu"), layers.Dense(3)])
conv = tf.lite.TFLiteConverter.from_keras_model(dense)
with contextlib.redirect_stdout(io.StringIO()):         # the converter prints a long summary; hide it
    plain = conv.convert()
    conv.optimizations = [tf.lite.Optimize.DEFAULT]       # 8-bit weights
    small = conv.convert()
print(len(plain) // 1024, "KB float32 tflite,", len(small) // 1024, "KB quantised")`;
const OUT_PREP = String.raw`['', '[UNK]', 'when', 'uploading', 'twice', 'refund'] [[18, 15, 4, 0, 0]]
[0.0, 2.45]
['[UNK]', 'free', 'pro'] [[0, 0, 1], [1, 0, 0]]
659 1.388 0.002
[1]
68 KB float32 tflite, 23 KB quantised`;

const PARTS = [
  ['tensors, Variables, eager mode', PY_TENSORS],
  ['GradientTape', PY_TAPE],
  ['a Sequential model and compile', PY_SEQ],
  ['fit, evaluate, predict', PY_FIT],
  ['the functional API: residual and two outputs', PY_FUNC],
  ['tf.data pipelines', PY_DATA],
  ['a custom training step and tf.function', PY_LOOP],
  ['callbacks: early stopping, checkpoints', PY_CB],
  ['tracing and retracing', PY_TRACE],
  ['saving: .keras, weights, SavedModel', PY_SAVE],
  ['the same model in PyTorch and Keras', PY_VS],
  ['preprocessing layers, class weights, TFLite', PY_PREP],
  ['practice: solutions', TK_PY_PRACTICE],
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

const TK_QA = [
  card('1. What is the difference between a tf.constant and a tf.Variable?', 'Constants cannot change; Variables can, through assign and its relatives. Model weights are Variables, and a GradientTape watches Variables automatically, constants only after tape.watch (step 2).'),
  card('2. How does GradientTape differ from PyTorch autograd?', 'Operations are recorded only inside the tape block; gradients are returned by tape.gradient rather than added to .grad, so nothing needs zeroing; an ordinary tape answers once, a persistent one several times (step 2).'),
  card('3. Sequential, functional or subclassed model: when do you use each?', 'Sequential for a plain stack; functional for branches, residuals and several inputs or outputs (step 5: a residual and two heads, 3,499 parameters); subclassing keras.Model for loops and research code.'),
  card('4. What does compile set, and what does from_logits mean?', 'The optimizer, the loss and the metrics. from_logits=True tells the loss the model returns raw scores, so it applies softmax or sigmoid itself; keep the last layer linear and set it to True (step 3).'),
  card('5. Sparse categorical vs categorical cross-entropy?', 'Same loss, different label format: sparse takes class ids, categorical takes one-hot rows. Both gave 0.408 in exercise 5. Use sparse for many classes to save memory.'),
  card('6. What does tf.function do, and what is retracing?', 'It traces Python once into a graph and runs the graph afterwards (step 7: 313 → 69 ms per epoch). A new graph is traced for each new input kind, including every new Python value (5 traces for 0..4 in step 9); pass tensors or an input_signature.'),
  card('7. How do you build an efficient input pipeline?', 'tf.data: from_tensor_slices or TFRecord files, cache, shuffle before batch, map with num_parallel_calls, batch, prefetch(AUTOTUNE). If the accelerator idles between steps, the pipeline is the bottleneck (step 6).'),
  card('8. How does early stopping work?', 'EarlyStopping watches a validation metric and stops after patience epochs without improvement; restore_best_weights puts back the best epoch. Step 8: stopped after 14 of 100 epochs, best at 9, test 0.967. Pair it with ModelCheckpoint.'),
  card('9. How do you save a Keras model for production?', '.keras for full models in Python, save_weights for weights only, and model.export to a SavedModel for TF Serving, LiteRT on phones or TensorFlow.js; a SavedModel runs without your Python code (step 10).'),
  card('10. PyTorch or TensorFlow, and what changes when you port code?', 'Same ideas, different spellings. Watch transposed Linear/Dense weights, NCHW vs NHWC images, swapped loss argument order and default int types (step 11). PyTorch leads in research and LLMs; TensorFlow in existing production, mobile and TPUs.'),
  card('11. Why put preprocessing layers inside a Keras model?', 'The saved model then takes raw text or numbers, so serving and mobile apps cannot apply different preprocessing than training. TextVectorization, Normalization and StringLookup learn their state with adapt on training data only (step 12).'),
  card('12. How do you deploy a Keras model to a phone?', 'Convert it with TFLiteConverter and usually quantise weights to 8 bits with Optimize.DEFAULT: the example shrank from 68 KB to 23 KB. Check accuracy after conversion, since quantisation can cost a little (step 12, 08 Model Quantization).'),
];

const TK_PRACTICE_CARDS = [
  card('1. Two tapes', 'With an ordinary tape, find d(x³ + 2x)/dx at x = 2. With a persistent tape, find d(v²)/dv and d(v³)/dv at v = 3.'),
  card('2. Count parameters and shapes', 'Dense 784 → 128 → 64 → 10 (no activations needed for counting). Then Conv2D(32, 3) on a (1, 28, 28, 1) batch, no padding: parameters and output shape.'),
  card('3. Count batches', 'tf.data.Dataset.range(1000).batch(64): how many batches? And with drop_remainder=True?'),
  card('4. Count the traces', 'A tf.function f(x, k) is called with k = 1.0, 2.0, 1.0 as Python floats. How many times is it traced?'),
  card('5. Two losses, one answer', 'Logits (1, 2, 0), true class 1. Compute SparseCategoricalCrossentropy with label 1 and CategoricalCrossentropy with [0, 1, 0], both from_logits.'),
  card('6. Normalization by hand', 'A Normalization layer is adapted on [2, 4, 6, 8]. What does it output for 6 and for 10?'),
  card('7. Embedding size', 'How many parameters does Embedding(input_dim=20000, output_dim=64) have?'),
  card('8. Class weights', '900 negatives and 100 positives. What class_weight values make both classes count equally (the “balanced” formula n / (2 × count))?'),
  card('9. Say it out loud', 'Explain to a friend what model.fit does in one epoch, and why you would ever write the loop yourself.', 'keep'),
];

// ---------------------------------------------------------------- views
/** The tf.data pipeline of part 6, left to right. */
const pipeGraph = () => graph({
  w: 620, h: 150, r: 18, title: 'a tf.data input pipeline', caption: 'Each stage is lazy: nothing runs until the model asks for the next batch. prefetch prepares the next batch while the model trains on this one.',
  nodes: [
    { id: 'a', x: 50, y: 75, box: 80, label: 'arrays', tone: 'a', sub: '1,347 rows' },
    { id: 's', x: 160, y: 75, box: 84, label: 'shuffle', tone: 'b' },
    { id: 'm', x: 270, y: 75, box: 84, label: 'map', tone: 'b', sub: 'augment' },
    { id: 'b', x: 380, y: 75, box: 84, label: 'batch(64)', tone: 'b', sub: '22 batches' },
    { id: 'p', x: 490, y: 75, box: 84, label: 'prefetch', tone: 'hot' },
    { id: 'f', x: 580, y: 75, box: 60, label: 'fit', tone: 'keep' },
  ],
  edges: [
    { from: 'a', to: 's', dir: true }, { from: 's', to: 'm', dir: true }, { from: 'm', to: 'b', dir: true },
    { from: 'b', to: 'p', dir: true }, { from: 'p', to: 'f', dir: true },
  ],
});
/** Tone for the PyTorch / TensorFlow comparison: highlight rows that differ in a way that bites. */
const differs = (i: number): Tone => ([2, 3, 4].includes(i) ? 'hot' : '');

export const lesson: Lesson = {
  id: '06-tensorflow',
  code,
  factsTitle: 'TensorFlow and Keras',
  factsFoot: 'Keras builds and trains the model in a few calls; TensorFlow underneath gives tapes, graphs, data pipelines and serving.',
  steps: [
  {
    label: 'Tensors',
    title: 'TensorFlow tensors: constants, Variables and eager mode',
    kind: 'Concept',
    body: [
      'TensorFlow has the same idea of a tensor as PyTorch: shape, dtype and device. <code>tf.constant([[1., 2., 3.], [4., 5., 6.]])</code> is (2, 3) float32 on CPU:0, and <code>tf.matmul(a, a, transpose_b=True)</code> gives the same [[14, 32], [32, 77]] as in the PyTorch lesson. <code>.numpy()</code> turns it back into a NumPy array.',
      'One difference that matters: a <code>tf.constant</code> cannot be changed (trying raised AttributeError). Anything that training must change, such as weights, is a <strong>tf.Variable</strong>, changed with <code>assign</code>, <code>assign_add</code> and similar. Keras layers create their weights as Variables for you.',
      'Whole numbers default to <strong>int32</strong> here, not int64 as in PyTorch. TensorFlow 2 runs <strong>eagerly</strong> by default: each line runs at once, like NumPy, which makes debugging easy. For speed it can compile Python functions into graphs (step 9). Keras 3 sits on top and can run on TensorFlow, JAX or PyTorch; here the backend is tensorflow.',
    ],
    example: { title: 'Constant or Variable?', steps: [
      'Input data, labels, fixed numbers: tf.constant (or plain NumPy).',
      'Weights, biases, counters that training changes: tf.Variable.',
      'v = tf.Variable([1., 2., 3.]); v.assign_add([1., 1., 1.]) → [2, 3, 4].',
      'A gradient tape watches Variables automatically (step 2).',
    ] },
    note: { title: 'In AI', text: 'TensorFlow 1 built a graph first and ran it later in a session; tutorials with tf.Session and placeholders are from that era. Everything here is TensorFlow 2, which is eager first.' },
    plain: [
      { term: 'tf.Variable', means: 'A tensor whose values can be changed in place.', everyday: 'A whiteboard instead of a printed page.', ai: 'How TensorFlow stores model weights.' },
      { term: 'eager execution', means: 'Running each operation immediately as Python reaches it.', everyday: 'Cooking step by step instead of writing the full recipe first.', ai: 'The default in TF 2; graphs come from tf.function.' },
      { term: 'Keras', means: 'The high-level API for building and training models.', everyday: 'A kit of ready parts on top of the raw materials.', ai: 'keras.Sequential, Model, fit and callbacks.' },
    ],
    lines: part(1),
    facts: [
      { label: 'a @ a.T', value: '[[14, 32], [32, 77]]' },
      { label: 'Default int', value: 'int32', hot: true },
      { label: 'Weights are', value: 'tf.Variable' },
      { label: 'Mode', value: 'eager by default' },
    ],
    view: () => row(
      table({ title: 'the same ideas, two spellings', cols: ['PyTorch', 'TensorFlow'],
        rows: [['torch.tensor', 'tf.constant'], ['tensor with requires_grad', 'tf.Variable'], ['a @ b', 'tf.matmul(a, b) or a @ b'], ['t.numpy()', 't.numpy()'], ['int64', 'int32']],
        lead: (i) => ['make data', 'trainable value', 'matrix product', 'back to NumPy', 'default int'][i], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_TENSORS, 'python', 'tensors.py'), output(OUT_TENSORS, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'GradientTape',
    title: 'GradientTape: TensorFlow’s autograd',
    kind: 'Step',
    body: [
      'TensorFlow records operations only inside a <strong>GradientTape</strong> block. Afterwards <code>tape.gradient(y, w)</code> returns the gradient. Same example as the PyTorch lesson: y = (w·x + 1)² at w = 3, x = 2 gives y = 49 and dy/dw = <strong>28</strong>.',
      'Two differences from PyTorch. Gradients are <strong>returned, not added</strong> to a .grad field, so there is nothing to zero. And an ordinary tape can be read only once: the second call raised “A non-persistent GradientTape can only be used to compute one set of gradients”. With <code>persistent=True</code> you can ask several times (28 and 27, for y and w³), then delete the tape to free memory.',
      'Variables are watched automatically. A constant is not, unless you call <code>tape.watch(c)</code>: then d(c²)/dc at c = 3 gives 6. Without watch, the gradient would be None, a common source of “why are my gradients None?” questions.',
    ],
    example: { title: 'd(w³)/dw at w = 3', steps: [
      'Rule: d(w³)/dw = 3w².',
      '3 × 3² = 3 × 9 = 27.',
      'The persistent tape gave 27, after first giving 28 for y.',
      'An ordinary tape would have refused the second question.',
    ] },
    note: { title: 'Watch out', text: 'A gradient of None usually means the tape could not connect the loss to that variable: the computation was outside the tape, went through NumPy (which the tape cannot see), or used a constant that was not watched.' },
    plain: [
      { term: 'GradientTape', means: 'A recorder of operations, used to compute gradients afterwards.', everyday: 'A dashcam you replay backwards.', ai: 'Used in custom training loops (step 7).' },
      { term: 'persistent tape', means: 'A tape that can answer more than one gradient question.', everyday: 'A recording you can replay several times.', ai: 'Needed for two losses or higher derivatives.' },
    ],
    lines: part(2),
    facts: [
      { label: 'dy/dw', value: '28' },
      { label: 'Second call', value: 'error', hot: true },
      { label: 'Persistent', value: '28 and 27' },
      { label: 'Zero gradients?', value: 'not needed' },
    ],
    view: () => row(
      table({ title: 'gradients in the two frameworks', cols: ['PyTorch', 'TensorFlow'],
        rows: [['always, for requires_grad', 'only inside a GradientTape'], ['added into .grad', 'returned by tape.gradient'], ['opt.zero_grad()', 'not needed'], ['torch.no_grad()', 'just compute outside the tape']],
        lead: (i) => ['recording', 'result', 'clearing', 'not recording'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_TAPE, 'python', 'tape.py'), output(OUT_TAPE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Sequential',
    title: 'A Keras model: Sequential, then compile',
    kind: 'Step',
    body: [
      '<code>keras.Sequential</code> stacks layers in order. The same MLP as in the PyTorch lesson (64 inputs → Dense 32 with ReLU → Dropout 0.2 → Dense 10) has the same <strong>2,410</strong> parameters: 2,080 + 0 + 330. <code>keras.Input(shape=(64,))</code> fixes the input size so the weights are created at once; the batch size shows as None, meaning “any”.',
      '<code>compile</code> attaches three things: the <strong>optimizer</strong> (Adam with learning rate 0.01), the <strong>loss</strong> and the <strong>metrics</strong> to report. The last layer has no activation, so it returns logits, and the loss is told so with <code>from_logits=True</code>. This is the Keras version of PyTorch’s “give CrossEntropyLoss logits”.',
      'Label format picks the loss: <strong>SparseCategoricalCrossentropy</strong> takes class ids (0 to 9), <strong>CategoricalCrossentropy</strong> takes one-hot rows; for the same prediction they give the same number (exercise 5). For yes/no use <strong>BinaryCrossentropy</strong>.',
    ],
    example: { title: 'Count the 2,410', steps: [
      'Dense(32) on 64 inputs: 64 × 32 + 32 = 2,080.',
      'Dropout: 0.',
      'Dense(10) on 32 inputs: 32 × 10 + 10 = 330.',
      'model.count_params() = <strong>2,410</strong>, the same as PyTorch.',
    ] },
    note: { title: 'Watch out', text: 'If the last layer already has activation="softmax", leave from_logits at False; if it returns logits, set it to True. Getting it wrong does not crash, it just trains worse, like the softmax bug in the PyTorch lesson.' },
    plain: [
      { term: 'compile', means: 'Choosing the optimizer, loss and metrics before training.', everyday: 'Setting the rules of the game before playing.', ai: 'Required before fit.' },
      { term: 'from_logits', means: 'A flag telling the loss that inputs are raw scores, not probabilities.', everyday: 'Telling the judge whether you are giving points or percentages.', ai: 'Keep the last layer linear and set it to True.' },
      { term: 'sparse vs categorical', means: 'Labels as class ids versus one-hot rows.', everyday: '“Answer 3” versus “a tick in the third box”.', ai: 'Sparse saves memory with many classes.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Parameters', value: '2,410', hot: true },
      { label: 'Batch size', value: 'None (any)' },
      { label: 'Last layer', value: 'logits' },
      { label: 'Loss', value: 'Sparse CE, from_logits' },
    ],
    view: () => row(
      table({ title: 'model.summary(), shortened', cols: ['output shape', 'parameters'],
        rows: [['(None, 32)', '2,080'], ['(None, 32)', '0'], ['(None, 10)', '330'], ['', '2,410']],
        lead: (i) => ['Dense(32, relu)', 'Dropout(0.2)', 'Dense(10)', 'total'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_SEQ, 'python', 'sequential.py'), output(OUT_SEQ, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'fit',
    title: 'fit, evaluate, predict: training in one call',
    kind: 'Step',
    body: [
      '<code>model.fit</code> runs the whole training loop: batches, forward, loss, gradients, updates, epochs, and a progress report. <code>validation_split=0.2</code> holds back the last 20% of the training rows and reports accuracy on them after each epoch, so you can watch for overfitting.',
      'On the digits: epoch 1 loss 1.934 and validation accuracy 0.704; epoch 5, 0.366 and 0.941; epoch 15, 0.133 and 0.959. <code>evaluate</code> on the untouched test set gives <strong>0.960</strong>, close to the 0.969 PyTorch reached (Keras trained on 80% of the rows here, because of the validation split).',
      '<code>predict</code> returns what the last layer outputs, here logits of shape (3, 10); take argmax for the class, or softmax for probabilities that sum to 1. <code>fit</code> returns a History whose <code>.history</code> dictionary holds the loss and metrics per epoch, ready to plot as learning curves.',
    ],
    example: { title: 'What fit does each epoch', steps: [
      'Split off the validation rows (once), shuffle the rest.',
      'For each batch of 64: forward with dropout on, loss, gradients, Adam update.',
      'At the end: run the validation rows with dropout off, record val_loss and val_accuracy.',
      'Call any callbacks (step 8).',
    ] },
    note: { title: 'Watch out', text: 'validation_split takes the last rows before shuffling. If your data is sorted (by class or by date), the validation set is not representative: shuffle first or pass validation_data explicitly.' },
    plain: [
      { term: 'fit', means: 'Keras’s built-in training loop.', everyday: 'An autopilot for the five-line loop.', ai: 'Handles epochs, batches, metrics and callbacks.' },
      { term: 'validation split', means: 'Training rows held back to check progress during training.', everyday: 'A practice exam taken between study sessions.', ai: 'Used for early stopping and tuning.' },
      { term: 'History', means: 'The record of loss and metrics per epoch returned by fit.', everyday: 'A training diary.', ai: 'Plot it to spot overfitting.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Epoch 1', value: 'val acc 0.704' },
      { label: 'Epoch 15', value: 'val acc 0.959' },
      { label: 'Test acc', value: '0.960', hot: true },
      { label: 'predict', value: 'logits (3, 10)' },
    ],
    view: () => row(
      table({ title: 'History, three epochs', cols: ['loss', 'val accuracy'],
        rows: [['1.934', '0.704'], ['0.366', '0.941'], ['0.133', '0.959']], lead: (i) => `epoch ${[1, 5, 15][i]}`, rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_FIT, 'python', 'fit.py'), output(OUT_FIT, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Functional API',
    title: 'The functional API: branches, residuals, several outputs',
    kind: 'Step',
    body: [
      'Sequential models are a straight line. The <strong>functional API</strong> treats layers as functions you call on tensors, so you can wire any graph: <code>h1 = Dense(32)(inp)</code>, <code>h2 = Dense(32)(h1)</code>, <code>res = Add()([h1, h2])</code> is a residual connection like the ones in ResNet and Transformers.',
      'This model also has <strong>two outputs</strong> from the same body: the digit (10 logits) and whether it is even (1 logit). It has <strong>3,499</strong> parameters: 2,080 + 1,056 + 330 + 33. Compile takes one loss per output, and fit takes one target per output.',
      'Trained together for 15 epochs it reached 0.969 on digits and 0.967 on even/odd. Learning two related tasks with one shared body is <strong>multi-task learning</strong>; the shared layers must learn features useful for both.',
    ],
    example: { title: 'Count the 3,499', steps: [
      'Dense(32) on 64: 2,080. Dense(32) on 32: 32 × 32 + 32 = 1,056.',
      'Add: 0 parameters.',
      'Digit head 32 × 10 + 10 = 330; even head 32 × 1 + 1 = 33.',
      'Total <strong>3,499</strong>.',
    ] },
    note: { title: 'In AI', text: 'The third way to build a Keras model is subclassing keras.Model and writing call(), like nn.Module in PyTorch. Use Sequential for straight stacks, functional for graphs, subclassing for unusual control flow.' },
    plain: [
      { term: 'functional API', means: 'Building a model by calling layers on tensors, then keras.Model(inputs, outputs).', everyday: 'Wiring a circuit board instead of stringing beads.', ai: 'Residuals, multiple inputs, multiple outputs.' },
      { term: 'multi-task learning', means: 'One model trained on several related tasks at once.', everyday: 'Learning Spanish and Italian together.', ai: 'Shared features, one head per task.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Outputs', value: '2' },
      { label: 'Parameters', value: '3,499' },
      { label: 'Digit acc', value: '0.969', hot: true },
      { label: 'Even/odd acc', value: '0.967' },
    ],
    view: () => row(
      table({ title: 'three ways to build a Keras model', cols: ['when'],
        rows: [['a plain stack of layers'], ['branches, residuals, several inputs or outputs'], ['loops, conditions, research code']],
        lead: (i) => ['keras.Sequential', 'functional: keras.Model(inputs, outputs)', 'subclass keras.Model'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_FUNC, 'python', 'functional.py'), output(OUT_FUNC, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'tf.data',
    title: 'tf.data: fast input pipelines',
    kind: 'Step',
    body: [
      '<code>tf.data.Dataset</code> is TensorFlow’s DataLoader. Build it from arrays with <code>from_tensor_slices</code>, then chain stages: <code>shuffle</code> (with a buffer as big as the data for a full shuffle), <code>map</code> for per-example work such as augmentation, <code>batch(64)</code>, and <code>prefetch(AUTOTUNE)</code> so the next batch is prepared while the model trains.',
      'The digits give the same <strong>22 batches</strong> per epoch as in PyTorch. Adding small random noise with <code>map</code> keeps the shape (64, 64). Pass the dataset straight to fit: this model reached <strong>0.971</strong> test accuracy with all 1,347 training rows.',
      'Order matters. <code>shuffle</code> before <code>batch</code> mixes examples; after, it only mixes whole batches. <code>cache()</code> after expensive loading avoids redoing it each epoch; <code>map(..., num_parallel_calls=AUTOTUNE)</code> runs the work on several cores.',
    ],
    example: { title: 'A typical pipeline, in order', steps: [
      'from_tensor_slices (or read files) → cache().',
      'shuffle(buffer) → map(augment, num_parallel_calls=AUTOTUNE).',
      'batch(64) → prefetch(AUTOTUNE).',
      'model.fit(ds, epochs=…).',
    ] },
    note: { title: 'In AI', text: 'Large datasets are stored as TFRecord files and streamed with tf.data, so training never waits for the disk. If the GPU sits idle between steps, the input pipeline is usually the bottleneck.' },
    plain: [
      { term: 'tf.data.Dataset', means: 'A chain of lazy steps that reads, transforms and batches data.', everyday: 'An assembly line feeding a machine.', ai: 'The standard TensorFlow input pipeline.' },
      { term: 'prefetch', means: 'Preparing the next batch while the current one is used.', everyday: 'Washing the next plate while the first one dries.', ai: 'Keeps the GPU busy.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Batches per epoch', value: '22' },
      { label: 'After map', value: '(64, 64)' },
      { label: 'Test acc', value: '0.971', hot: true },
      { label: 'Last stage', value: 'prefetch' },
    ],
    view: () => row(
      pipeGraph(),
      col(codeBox(PY_DATA, 'python', 'pipeline.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Custom loop',
    title: 'A custom training step, and what tf.function buys',
    kind: 'Step',
    body: [
      'When fit is not flexible enough (GANs, odd losses, research), write the step yourself: forward inside a GradientTape with <code>training=True</code>, the loss, <code>tape.gradient</code> for all <code>trainable_variables</code>, then <code>optimizer.apply_gradients</code>. It is the PyTorch loop with the same parts in a different order, and no zero_grad. This model reached 0.967.',
      'Note Keras losses take <strong>(targets, predictions)</strong>, the opposite order to PyTorch’s <code>F.cross_entropy(predictions, targets)</code>. Swapping them often runs without an error and gives nonsense.',
      'Wrapping the step in <code>tf.function</code> traces the Python once and runs a compiled graph afterwards. Per epoch, the eager step took <strong>313 ms</strong> and the tf.function version <strong>69 ms</strong>, about 4.5 times faster. <code>fit</code> already does this for you; in a hand-written loop you must add it yourself.',
    ],
    example: { title: 'Same step, two frameworks', steps: [
      'PyTorch: loss = loss_fn(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step().',
      'Keras: with tf.GradientTape() as tape: loss = loss_fn(yb, model(xb, training=True)).',
      'grads = tape.gradient(loss, model.trainable_variables).',
      'opt.apply_gradients(zip(grads, model.trainable_variables)).',
    ] },
    note: { title: 'Watch out', text: 'Pass training=True during training and training=False when predicting. In a custom loop Keras cannot guess the mode, and dropout or batch-norm will behave wrongly, the TensorFlow version of forgetting model.eval().' },
    plain: [
      { term: 'tf.function', means: 'A decorator that turns a Python function into a TensorFlow graph.', everyday: 'Recording a macro once and replaying it.', ai: 'Speeds up custom training steps.' },
      { term: 'apply_gradients', means: 'The optimizer call that updates variables from gradients.', everyday: 'Turning each knob by the amount you worked out.', ai: 'Keras’s opt.step().' },
    ],
    lines: part(7),
    facts: [
      { label: 'Eager', value: '313 ms per epoch' },
      { label: 'tf.function', value: '69 ms per epoch', hot: true },
      { label: 'Test acc', value: '0.967' },
      { label: 'Loss order', value: '(targets, predictions)' },
    ],
    view: () => row(
      table({ title: 'one epoch of the custom step, this CPU', cols: ['ms per epoch'],
        rows: [['313'], ['69']], lead: (i) => ['eager Python', 'tf.function graph'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_LOOP, 'python', 'custom_loop.py'), output(OUT_LOOP, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Callbacks',
    title: 'Callbacks: early stopping and checkpoints',
    kind: 'Step',
    body: [
      'A <strong>callback</strong> is code that fit runs at set moments, such as the end of each epoch. The two everyone uses: <strong>EarlyStopping</strong> stops when the validation loss has not improved for <code>patience</code> epochs, and <strong>ModelCheckpoint</strong> saves the model whenever it is the best so far.',
      'A deliberately large model (two Dense layers of 256) was given 100 epochs. Validation loss was lowest at epoch 9 (0.137), then rose, the overfitting curve from the Neural Networks lesson. With patience 5, training stopped after <strong>14 epochs</strong>, and <code>restore_best_weights=True</code> put back the epoch-9 weights, which scored 0.967 on the test set. Without restoring, you keep the worse last epoch (validation loss 0.261).',
      'Other common callbacks: ReduceLROnPlateau (lower the learning rate when progress stalls), TensorBoard (live charts), and CSVLogger. In PyTorch you write these few lines yourself inside the loop.',
    ],
    example: { title: 'Patience 5, step by step', steps: [
      'Epoch 9: best validation loss so far, 0.137; checkpoint saved.',
      'Epochs 10 to 14: no improvement, the counter reaches 5.',
      'Training stops after epoch 14 instead of 100.',
      'restore_best_weights loads epoch 9 back.',
    ] },
    note: { title: 'In AI', text: 'Early stopping is a form of regularisation: it limits how far the model can fit noise. Keep the test set out of it; the validation set chooses the epoch, the test set reports the result.' },
    plain: [
      { term: 'callback', means: 'A function the training loop calls at set moments.', everyday: 'An alarm that rings after each lap.', ai: 'Early stopping, checkpoints, logging, schedules.' },
      { term: 'patience', means: 'How many epochs without improvement to allow before stopping.', everyday: 'How long you wait for a late bus.', ai: 'Usually 3 to 10 epochs.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Epochs run', value: '14 of 100', hot: true },
      { label: 'Best epoch', value: '9 (val loss 0.137)' },
      { label: 'Last epoch', value: 'val loss 0.261' },
      { label: 'Test acc, restored', value: '0.967' },
    ],
    view: () => row(
      table({ title: 'validation loss with early stopping', cols: ['validation loss', 'action'],
        rows: [['0.137', 'best: checkpoint saved'], ['higher', 'patience counter 1 to 5'], ['0.261', 'stop, restore epoch 9']],
        lead: (i) => ['epoch 9', 'epochs 10-14', 'epoch 14'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') }),
      col(codeBox(PY_CB, 'python', 'callbacks.py'), output(OUT_CB, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Graphs',
    title: 'tf.function in depth: tracing and the retracing trap',
    kind: 'Concept',
    body: [
      'The first call to a tf.function <strong>traces</strong> it: Python runs once and every TensorFlow operation is recorded into a graph (the small <code>scale</code> function became a graph of 4 ops). Later calls run the graph and skip the Python, which is where the speed comes from.',
      'The trap: a graph is made for each new <em>kind</em> of input. Tensors of the same shape and dtype reuse one graph, but every new <strong>Python value</strong> counts as a new kind. Calling <code>scale</code> with the Python numbers 0 to 4 traced it <strong>5 times</strong>; with tensors, once. In a training loop that passes a Python number (a step counter, a learning rate), this silently retraces every step and is slower than eager code.',
      'Python side effects run only while tracing: the Python <code>print</code> inside <code>show</code> ran once for two calls. Use <code>tf.print</code> for printing inside graphs, tensors (not Python numbers) for values that change, and <code>tf.cond</code> / <code>tf.while_loop</code> (or AutoGraph’s automatic conversion of if and for on tensors) for control flow.',
    ],
    example: { title: 'How many graphs?', steps: [
      'f(tf.constant(1.0), 1.0): new → trace 1.',
      'f(tf.constant(1.0), 2.0): new Python value → trace 2.',
      'f(tf.constant(1.0), 1.0): seen before → reuse.',
      'Total 2 (exercise 4).',
    ] },
    note: { title: 'Watch out', text: 'TensorFlow warns about “excessive retracing” when this happens often. Fix it by passing tensors, or by giving tf.function an input_signature with fixed shapes and dtypes.' },
    plain: [
      { term: 'tracing', means: 'Running a function once to record its operations into a graph.', everyday: 'Writing down a recipe while cooking it the first time.', ai: 'Happens on the first call to a tf.function.' },
      { term: 'retracing', means: 'Building a new graph because the inputs changed kind.', everyday: 'Rewriting the recipe for every guest.', ai: 'A hidden slowdown in tf.function code.' },
      { term: 'AutoGraph', means: 'TensorFlow’s conversion of Python if and for into graph operations.', everyday: 'A translator for control flow.', ai: 'Lets you write normal Python inside tf.function.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Python ints 0-4', value: '5 traces', hot: true },
      { label: 'Tensors 0-4', value: '1 trace' },
      { label: 'Python print', value: 'once, while tracing' },
      { label: 'Graph size', value: '4 ops' },
    ],
    view: () => row(
      table({ title: 'what triggers a new trace', cols: ['new graph?'],
        rows: [['no'], ['yes'], ['yes, for each new value'], ['no']],
        lead: (i) => ['same shape and dtype tensor', 'different shape or dtype', 'a different Python number', 'with an input_signature'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TRACE, 'python', 'tracing.py'), output(OUT_TRACE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Saving',
    title: 'Saving: .keras files, weights, and SavedModel for serving',
    kind: 'Step',
    body: [
      '<code>model.save("digits.keras")</code> writes one file (51.1 KB here) with the architecture, the weights and the optimizer state. <code>keras.models.load_model</code> rebuilds the model with no code needed, and it gave the same predictions and the same 0.960 test accuracy, with its Adam state ready to continue training.',
      '<code>save_weights</code> / <code>load_weights</code> store weights only, like a PyTorch state_dict: you must build the same model first. A fresh model scored 0.109 (guessing); after load_weights, 0.960.',
      'For production, <code>model.export(path)</code> writes a <strong>SavedModel</strong>: a graph plus weights that runs without your Python code. The loaded copy’s <code>serve</code> function gave the same outputs. SavedModels are what TF Serving, TensorFlow.js converters and LiteRT (formerly TensorFlow Lite, for phones) start from.',
    ],
    example: { title: 'Which format?', steps: [
      'Keep working in Python, resume training: .keras.',
      'Same code, only new weights: .weights.h5.',
      'Serve from a server, a phone or a browser: model.export → SavedModel.',
      'Share with PyTorch users: ONNX or safetensors.',
    ] },
    note: { title: 'Watch out', text: 'Loading a .keras file that uses custom layers needs those classes registered or passed in custom_objects. Like pickles in PyTorch, only load models from sources you trust.' },
    plain: [
      { term: '.keras file', means: 'Keras’s single-file format with architecture, weights and optimizer.', everyday: 'A full backup you can restore anywhere.', ai: 'The default way to save Keras models.' },
      { term: 'SavedModel', means: 'TensorFlow’s format of graph plus weights, independent of Python code.', everyday: 'A sealed appliance that just works when plugged in.', ai: 'Used by TF Serving, LiteRT and TensorFlow.js.' },
    ],
    lines: part(10),
    facts: [
      { label: '.keras file', value: '51.1 KB' },
      { label: 'Reloaded', value: 'same predictions', hot: true },
      { label: 'Fresh → weights', value: '0.109 → 0.960' },
      { label: 'SavedModel', value: 'serves the same' },
    ],
    view: () => row(
      table({ title: 'saving formats', cols: ['holds', 'needs your code to load?'],
        rows: [['architecture, weights, optimizer', 'no (unless custom layers)'], ['weights only', 'yes'], ['graph and weights', 'no, not even Python']],
        lead: (i) => ['model.save(".keras")', 'save_weights(".weights.h5")', 'model.export() SavedModel'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SAVE, 'python', 'saving.py'), output(OUT_SAVE, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'PyTorch or TensorFlow? The same model in both',
    kind: 'Why it matters',
    body: [
      'The same MLP has <strong>2,410</strong> parameters in both, and the same logits give the same cross-entropy, 0.241. The ideas transfer one to one; the differences that cause bugs when moving code are small and specific.',
      'Weights are stored transposed: a PyTorch Linear(64, 32) weight is (32, 64), a Keras Dense kernel is (64, 32), so copying weights between them needs a transpose. Images are <strong>channels-last</strong> in Keras, (8, 32, 32, 16) out of a Conv2D, and <strong>channels-first</strong> in PyTorch, (8, 16, 32, 32). Losses take arguments in opposite orders, and default integers differ (int32 vs int64).',
      'Where each is used: research and most new LLM work are in PyTorch, as is the Hugging Face ecosystem. TensorFlow remains common in existing production systems, on phones and edge devices through LiteRT, in browsers through TensorFlow.js, and on Google’s TPUs (along with JAX). Keras 3 can run the same model code on TensorFlow, JAX or PyTorch.',
    ],
    example: { title: 'Porting a Linear layer’s weights', steps: [
      'PyTorch weight W has shape (out, in) = (32, 64).',
      'Keras kernel K has shape (in, out) = (64, 32).',
      'K = W.T; the bias copies as it is.',
      'Check: both models give the same outputs on the same input.',
    ] },
    note: { title: 'In AI', text: 'In interviews, say which you have used and show you know the other’s names for the same ideas. Most companies care that you understand training, not which framework spells it.' },
    plain: [
      { term: 'channels-last / first', means: 'Whether the colour channel is the last or second dimension of an image batch.', everyday: 'Writing a date as day-month or month-day.', ai: 'Keras: (N, H, W, C). PyTorch: (N, C, H, W).' },
      { term: 'LiteRT', means: 'TensorFlow’s runtime for phones and small devices, formerly TensorFlow Lite.', everyday: 'A pocket edition of the model.', ai: 'On-device models in Android apps.' },
      { term: 'Keras 3', means: 'Keras that runs on TensorFlow, JAX or PyTorch.', everyday: 'One remote for three TVs.', ai: 'Write the model once, pick the backend.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Parameters', value: '2,410 in both' },
      { label: 'Weight shape', value: '(32, 64) vs (64, 32)', hot: true },
      { label: 'Conv output', value: 'NHWC vs NCHW' },
      { label: 'Same loss', value: '0.241' },
    ],
    view: () => row(
      table({ title: 'PyTorch and TensorFlow / Keras, side by side', cols: ['PyTorch', 'TensorFlow / Keras'],
        rows: [['nn.Module, forward', 'keras.Model, call'], ['your own loop', 'fit (or GradientTape)'], ['Linear weight (out, in)', 'Dense kernel (in, out)'], ['images (N, C, H, W)', 'images (N, H, W, C)'], ['loss(pred, target)', 'loss(target, pred)'], ['DataLoader', 'tf.data'], ['state_dict, safetensors', '.keras, SavedModel']],
        lead: (i) => ['model', 'training', 'weights', 'images', 'loss order', 'data', 'saving'][i], rowTone: differs }),
      col(
        codeBox(PY_VS, 'python', 'both.py'),
        output(OUT_VS, { title: 'Output', tone: (i) => (i === 1 || i === 2 || i === 3 ? 'hot' : i === 4 ? 'keep' : '') }),
        callout('Port weights with a transpose, and convert image batches between NHWC and NCHW.', 'hot'),
      ),
    ),
  },
  {
    label: 'Preprocessing',
    title: 'Preprocessing layers, Embedding, BatchNorm, class weights and TFLite',
    kind: 'Toolkit',
    body: [
      'Keras can do preprocessing inside the model, so the saved model takes raw input. <code>TextVectorization</code> learns a vocabulary with <code>adapt</code> and turns text into padded token ids (“app crashes twice” → [18, 15, 4, 0, 0]); <code>Normalization</code> learns a mean and spread (20 → 0.0, 40 → 2.45); <code>StringLookup</code> one-hot encodes categories, with unseen ones such as “team” going to [UNK].',
      'A text model chains them: TextVectorization, then <code>Embedding</code> (token id → learned vector), average pooling, Dense, <code>BatchNormalization</code> and a softmax. <code>class_weight</code> in fit makes a rarer class count more in the loss; here question counted double. The 659-parameter model learned the 5 tickets and labelled “app crashes again” as bug (class 1).',
      'To run on a phone or a small device, convert with <code>tf.lite.TFLiteConverter</code>: the float32 model was 68 KB, and with default 8-bit weight quantisation 23 KB, about a third.',
    ],
    example: { title: 'From raw text to a phone', steps: [
      'adapt TextVectorization on training text only.',
      'Embedding + pooling + Dense makes a fast baseline classifier.',
      'class_weight for imbalanced labels.',
      'TFLiteConverter with Optimize.DEFAULT for mobile.',
    ] },
    note: { title: 'Watch out', text: 'Call adapt on the training data only, like fitting a scaler; adapting on all data leaks test statistics. With preprocessing inside the model, the server and the phone cannot drift from what training saw.' },
    plain: [
      { term: 'adapt', means: 'Learn a preprocessing layer’s state (vocabulary, mean) from data.', everyday: 'Learning the house rules before you start.', ai: 'Like fit on a scaler.' },
      { term: 'class_weight', means: 'Multiply the loss of some classes.', everyday: 'Counting a rare vote twice so it is heard.', ai: 'Imbalanced labels.' },
      { term: 'TFLite', means: 'A small runtime and file format for phones and devices.', everyday: 'A travel edition of a book.', ai: 'On-device models.' },
    ],
    lines: part(12),
    facts: [
      { label: '“app crashes twice”', value: '[18, 15, 4, 0, 0]' },
      { label: 'Normalization(40)', value: '2.45' },
      { label: 'Prediction', value: 'bug (class 1)', hot: true },
      { label: 'TFLite', value: '68 KB → 23 KB' },
    ],
    view: () => row(
      table({ title: 'the text model', cols: ['does'], lead: (i) => ['TextVectorization', 'Embedding(50, 8)', 'GlobalAveragePooling1D', 'Dense + BatchNorm', 'Dense(3, softmax)'][i],
        rows: [['text → 5 token ids'], ['id → vector of 8'], ['average the vectors'], ['16 features, normalised'], ['3 class probabilities']], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_PREP, 'python', 'preprocessing.py'), output(OUT_PREP, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about TensorFlow and Keras',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 6 and 10 test whether you understand the framework rather than its API: how gradients are recorded, what tf.function does, and what changes when you move code between frameworks.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'If you mainly use PyTorch, say so, then answer TensorFlow questions by mapping each idea to its PyTorch twin, as step 11 does. Interviewers value knowing the concepts and the traps more than remembering every API name.' },
    view: () => row(col(...TK_QA.slice(0, 6)), col(...TK_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 13 of the code panel); the file runs on its own.',
      'Exercises 1, 2 and 5 repeat ideas from earlier lessons in TensorFlow’s words. Exercises 3 and 4 check the two things that most often surprise people: last batches and retracing.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rebuild the CNN from the CNNs lesson in Keras with Conv2D and MaxPooling2D on the digits reshaped to (8, 8, 1), train it with fit and EarlyStopping, and compare its accuracy and parameter count with the PyTorch version.' },
    lines: part(13),
    view: () => row(
      col(...TK_PRACTICE_CARDS),
      col(
        codeBox(TK_PY_PRACTICE, 'python', 'practice.py'),
        output(TK_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
