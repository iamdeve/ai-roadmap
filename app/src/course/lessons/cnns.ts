// 06 · CNNs: convolutional neural networks, from one filter to ResNet. Why a
// dense layer cannot take a photo, convolution by hand (a vertical-edge
// filter), output size with padding and stride, channels / filters /
// parameter counts / receptive field and 1×1 convolutions, pooling, a small
// CNN against an MLP on 8×8 digits, what happens when images shift, data
// augmentation, residual connections and vanishing gradients, transfer
// learning with frozen layers, and the patch embedding that turns an image
// into tokens for Vision Transformers and multimodal LLMs.
//
// Drawn as flat 2D diagrams: the image, filter and output grids, the pooling
// windows, a real digit, the accuracy-under-shift chart and the residual
// block. Every output below was printed by Python 3.13 with NumPy 2.5.5,
// scikit-learn 1.10.0 and PyTorch 2.15.0 on a CPU (run, not typed). The
// snippets ran one after another in one Python session, so later ones reuse
// img, count, X, cnn, mlp, fit, acc, net, flat and shift.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`import numpy as np, torch, torch.nn as nn
torch.manual_seed(0)
img = torch.rand(1, 3, 224, 224)        # batch, channels, height, width
print("image tensor:", tuple(img.shape))
count = lambda m: sum(p.numel() for p in m.parameters())
dense = nn.Linear(3 * 224 * 224, 1000)
conv = nn.Conv2d(3, 64, kernel_size=3, padding=1)
print(f"dense 150,528 -> 1,000: {count(dense):,} parameters")
print(f"conv 3 -> 64, 3x3:      {count(conv):,} parameters")
print("conv output:", tuple(conv(img).shape))`;
const OUT_WHY = String.raw`image tensor: (1, 3, 224, 224)
dense 150,528 -> 1,000: 150,529,000 parameters
conv 3 -> 64, 3x3:      1,792 parameters
conv output: (1, 64, 224, 224)`;
const PY_CONV = String.raw`image = np.array([[0, 0, 0, 9, 9, 9]] * 6, dtype=float)
kernel = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=float)   # vertical edges
out = np.zeros((4, 4))
for i in range(4):                  # slide down
    for j in range(4):              # slide across
        patch = image[i:i + 3, j:j + 3]
        out[i, j] = (patch * kernel).sum()
print("by hand:\n", out)
F = torch.nn.functional
t = F.conv2d(torch.tensor(image).view(1, 1, 6, 6),
             torch.tensor(kernel).view(1, 1, 3, 3))
print("PyTorch matches:", np.allclose(t[0, 0].numpy(), out))
print("top row of patch (0, 1):", image[0:3, 1:4][0])`;
const OUT_CONV = String.raw`by hand:
 [[ 0. 27. 27.  0.]
 [ 0. 27. 27.  0.]
 [ 0. 27. 27.  0.]
 [ 0. 27. 27.  0.]]
PyTorch matches: True
top row of patch (0, 1): [0. 0. 9.]`;
const PY_SIZE = String.raw`x = torch.rand(1, 1, 28, 28)
for k, p, s in [(3, 0, 1), (3, 1, 1), (5, 2, 1), (3, 1, 2), (7, 3, 2)]:
    y_ = nn.Conv2d(1, 1, k, stride=s, padding=p)(x)
    formula = (28 - k + 2 * p) // s + 1
    print(f"k={k} p={p} s={s}: out {tuple(y_.shape[2:])}"
          f"  formula {formula}")`;
const OUT_SIZE = String.raw`k=3 p=0 s=1: out (26, 26)  formula 26
k=3 p=1 s=1: out (28, 28)  formula 28
k=5 p=2 s=1: out (28, 28)  formula 28
k=3 p=1 s=2: out (14, 14)  formula 14
k=7 p=3 s=2: out (14, 14)  formula 14`;
const PY_CHAN = String.raw`c1 = nn.Conv2d(3, 16, 3)          # 16 filters, each 3 x 3 x 3
print("weight", tuple(c1.weight.shape), "bias", tuple(c1.bias.shape))
print("parameters:", count(c1), "= 16 x (3*3*3 + 1)")
c2 = nn.Conv2d(16, 32, 3)
print("next layer:", tuple(c2.weight.shape), count(c2))
squeeze = nn.Conv2d(256, 64, 1)    # 1 x 1: mixes channels only
print("1x1 conv 256 -> 64:", count(squeeze), "parameters")
for depth in (1, 2, 3):           # receptive field
    probe = torch.zeros(1, 1, 11, 11, requires_grad=True)
    stack = nn.Sequential(*[nn.Conv2d(1, 1, 3) for _ in range(depth)])
    o = stack(probe)
    o[0, 0, o.shape[2] // 2, o.shape[3] // 2].backward()
    print(f"{depth} conv layer(s): one output sees",
          int((probe.grad != 0).sum()), "pixels")`;
const OUT_CHAN = String.raw`weight (16, 3, 3, 3) bias (16,)
parameters: 448 = 16 x (3*3*3 + 1)
next layer: (32, 16, 3, 3) 4640
1x1 conv 256 -> 64: 16448 parameters
1 conv layer(s): one output sees 9 pixels
2 conv layer(s): one output sees 25 pixels
3 conv layer(s): one output sees 49 pixels`;
const PY_POOL = String.raw`fm = torch.tensor([[1., 3, 2, 0],
                   [4, 6, 1, 1],
                   [0, 2, 5, 7],
                   [1, 1, 3, 8]]).view(1, 1, 4, 4)
print("max pool 2x2:", nn.MaxPool2d(2)(fm)[0, 0].tolist())
print("avg pool 2x2:", nn.AvgPool2d(2)(fm)[0, 0].tolist())
print("global avg:  ", nn.AdaptiveAvgPool2d(1)(fm).item())
moved = torch.roll(fm, shifts=1, dims=3)   # shift right 1
print("max pool, shifted:", nn.MaxPool2d(2)(moved)[0, 0].tolist())`;
const OUT_POOL = String.raw`max pool 2x2: [[6.0, 2.0], [2.0, 8.0]]
avg pool 2x2: [[3.5, 1.0], [1.0, 5.75]]
global avg:   2.8125
max pool, shifted: [[4.0, 6.0], [8.0, 5.0]]`;
const PY_DIGITS = String.raw`from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
d = load_digits()                    # 1,797 images, 8 x 8
X = torch.tensor(d.images / 16, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(d.target)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)
def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 2 * 2, 10))
def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 80),
                         nn.ReLU(), nn.Linear(80, 10))
def fit(make, Xa, ya, epochs=30, seed=0, aug=None):
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xa)).split(32):
            xb = Xa[idx] if aug is None else aug(Xa[idx])
            opt.zero_grad()
            loss_fn(model(xb), ya[idx]).backward()
            opt.step()
    return model.eval()
def acc(model, Xs, ys):
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()
h = Xtr[:1]
for layer in cnn():
    h = layer(h)
    print(f"{type(layer).__name__:9} -> {tuple(h.shape[1:])}")
net, flat = fit(cnn, Xtr, ytr), fit(mlp, Xtr, ytr)
print("parameters: CNN", count(net), " MLP", count(flat))
print(f"test accuracy: CNN {acc(net, Xte, yte):.3f}"
      f"  MLP {acc(flat, Xte, yte):.3f}")`;
const OUT_DIGITS = String.raw`Conv2d    -> (16, 8, 8)
ReLU      -> (16, 8, 8)
MaxPool2d -> (16, 4, 4)
Conv2d    -> (32, 4, 4)
ReLU      -> (32, 4, 4)
MaxPool2d -> (32, 2, 2)
Flatten   -> (128,)
Linear    -> (10,)
parameters: CNN 6090  MLP 6010
test accuracy: CNN 0.985  MLP 0.974`;
const PY_SHIFT = String.raw`def shift(Xs, dx):                   # move every image dx pixels right
    out = torch.zeros_like(Xs)
    if dx >= 0:
        out[..., dx:] = Xs[..., :8 - dx]
    else:
        out[..., :dx] = Xs[..., -dx:]
    return out
for dx in (0, 1, 2):
    print(f"shifted {dx} px: CNN {acc(net, shift(Xte, dx), yte):.3f}"
          f"  MLP {acc(flat, shift(Xte, dx), yte):.3f}")`;
const OUT_SHIFT = String.raw`shifted 0 px: CNN 0.985  MLP 0.974
shifted 1 px: CNN 0.691  MLP 0.476
shifted 2 px: CNN 0.391  MLP 0.126`;
const PY_AUG = String.raw`gen = torch.Generator().manual_seed(1)
def random_shift(xb):                # augmentation: a new copy each batch
    dx = int(torch.randint(-2, 3, (1,), generator=gen))
    return shift(xb, dx)
aug_net = fit(cnn, Xtr, ytr, aug=random_shift)
for dx in (0, 1, 2):
    print(f"shifted {dx} px: plain CNN {acc(net, shift(Xte, dx), yte):.3f}"
          f"  augmented CNN {acc(aug_net, shift(Xte, dx), yte):.3f}")`;
const OUT_AUG = String.raw`shifted 0 px: plain CNN 0.985  augmented CNN 0.970
shifted 1 px: plain CNN 0.691  augmented CNN 0.969
shifted 2 px: plain CNN 0.391  augmented CNN 0.978`;
const PY_RES = String.raw`class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1))
    def forward(self, x):
        return torch.relu(x + self.body(x))   # the skip connection
def first_grad(model, weight):
    torch.manual_seed(0)
    model(torch.rand(8, 8, 16, 16)).pow(2).mean().backward()
    return weight.grad.norm().item()
torch.manual_seed(0)
plain = nn.Sequential(*[m for _ in range(20) for m in
                        (nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())])
torch.manual_seed(0)
res = nn.Sequential(*[Residual(8) for _ in range(10)])
print("20 conv layers each; gradient size at layer 1:")
print(f"  plain stack: {first_grad(plain, plain[0].weight):.2e}")
print(f"  residual:    {first_grad(res, res[0].body[0].weight):.2e}")`;
const OUT_RES = String.raw`20 conv layers each; gradient size at layer 1:
  plain stack: 5.18e-11
  residual:    3.76e-01`;
const PY_TRANSFER = String.raw`old, new = ytr < 5, ytr >= 5         # pretrain on digits 0-4
base = fit(cnn, Xtr[old], ytr[old])
few = torch.cat([torch.where(ytr == c)[0][:10] for c in range(5, 10)])
test = yte >= 5
print("new task: digits 5-9 from", len(few), "images")
scratch = fit(cnn, Xtr[few], ytr[few])
for p in base.parameters():          # freeze the conv layers
    p.requires_grad = False
base[-1] = nn.Linear(128, 10)        # a fresh head, trainable
trainable = sum(p.numel() for p in base.parameters() if p.requires_grad)
print("trainable after freezing:", trainable, "of", count(base))
torch.manual_seed(0)
opt = torch.optim.Adam(base[-1].parameters(), lr=0.01)
for _ in range(30):
    for idx in torch.randperm(len(few)).split(32):
        opt.zero_grad()
        nn.functional.cross_entropy(
            base(Xtr[few][idx]), ytr[few][idx]).backward()
        opt.step()
base.eval()
print(f"from scratch: {acc(scratch, Xte[test], yte[test]):.3f}"
      f"   frozen features: {acc(base, Xte[test], yte[test]):.3f}")`;
const OUT_TRANSFER = String.raw`new task: digits 5-9 from 50 images
trainable after freezing: 1290 of 6090
from scratch: 0.944   frozen features: 0.918`;
const PY_PATCH = String.raw`patchify = nn.Conv2d(3, 768, kernel_size=16, stride=16)  # ViT-Base
tokens = patchify(img)                       # img from part 1
print("feature map:", tuple(tokens.shape))
seq = tokens.flatten(2).transpose(1, 2)      # (batch, tokens, dim)
print("as a sequence:", tuple(seq.shape))
print(f"patch embedding parameters: {count(patchify):,}")`;
const OUT_PATCH = String.raw`feature map: (1, 768, 14, 14)
as a sequence: (1, 196, 768)
patch embedding parameters: 590,592`;
const CNN_PY_PRACTICE = String.raw`import numpy as np, torch, torch.nn as nn
# P1. output sizes: 32x32 -> conv 5 -> pool 2 -> conv 3, stride 2, pad 1
size = lambda n, k, p=0, s=1: (n - k + 2 * p) // s + 1
a = size(32, 5); b = a // 2; c = size(b, 3, p=1, s=2)
x = torch.rand(1, 3, 32, 32)
net = nn.Sequential(nn.Conv2d(3, 8, 5), nn.MaxPool2d(2),
                    nn.Conv2d(8, 8, 3, stride=2, padding=1))
print("P1", a, b, c, tuple(net(x).shape[2:]))
# P2. parameters
count = lambda m: sum(p.numel() for p in m.parameters())
print("P2", count(nn.Conv2d(3, 32, 5)), count(nn.Conv2d(32, 64, 3)),
      count(nn.Conv2d(32, 64, 3, bias=False)))
# P3. convolve by hand, stride 1
im = np.array([[1, 2, 0, 1], [0, 1, 3, 1],
               [2, 1, 0, 0], [1, 0, 1, 2]], dtype=float)
k = np.array([[1, 0], [0, -1]], dtype=float)
out = np.array([[(im[i:i + 2, j:j + 2] * k).sum() for j in range(3)]
                for i in range(3)])
print("P3", out.astype(int).tolist())
# P4. a horizontal-edge kernel on a vertical edge and a horizontal edge
kv = np.array([[-1, 0, 1]] * 3, dtype=float)
kh = kv.T
F = torch.nn.functional
def conv(image, kern):
    return F.conv2d(torch.tensor(image).view(1, 1, 6, 6),
                    torch.tensor(kern).view(1, 1, 3, 3))[0, 0]
vert = np.array([[0, 0, 0, 9, 9, 9]] * 6, dtype=float)
horiz = vert.T.copy()
print("P4", conv(vert, kh)[0].tolist(), conv(horiz, kh)[:, 0].tolist())
# P5. receptive field of conv3 -> pool2 -> conv3 (avg pool, so every
# pixel gets a gradient; max pool sends it only to the winner)
probe = torch.zeros(1, 1, 16, 16, requires_grad=True)
torch.manual_seed(0)
stack = nn.Sequential(nn.Conv2d(1, 1, 3), nn.AvgPool2d(2), nn.Conv2d(1, 1, 3))
o = stack(probe)
o[0, 0, 2, 2].backward()
rows = (probe.grad[0, 0] != 0).any(1).sum().item()
print("P5", f"{rows} x {rows} =", int((probe.grad != 0).sum()), "pixels")`;
const CNN_OUT_PRACTICE = String.raw`P1 28 14 7 (7, 7)
P2 2432 18496 18432
P3 [[0, -1, -1], [-1, 1, 3], [2, 0, -2]]
P4 [0.0, 0.0, 0.0, 0.0] [0.0, 27.0, 27.0, 0.0]
P5 8 x 8 = 64 pixels`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why convolution: count the parameters', PY_WHY],
  ['convolution by hand', PY_CONV],
  ['output size: kernel, padding, stride', PY_SIZE],
  ['channels, parameters, receptive field', PY_CHAN],
  ['pooling', PY_POOL],
  ['a small CNN against an MLP on digits', PY_DIGITS],
  ['shift the test digits', PY_SHIFT],
  ['data augmentation', PY_AUG],
  ['residual connections', PY_RES],
  ['transfer learning', PY_TRANSFER],
  ['patch embedding (ViT)', PY_PATCH],
  ['practice: solutions', CNN_PY_PRACTICE],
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

const CNN_QA = [
  card('1. Why use convolutions instead of dense layers for images?', 'Local connections and weight sharing. A dense layer from a 224 × 224 photo to 1,000 neurons needs 150,529,000 weights; a 3 × 3 conv with 64 filters needs 1,792 and keeps the pixel layout. Fewer weights means less overfitting, and one filter finds its pattern anywhere (step 1).'),
  card('2. Walk me through what a convolution computes.', 'Slide a small filter over the input; at each position multiply it element by element with the patch under it and sum. A vertical-edge filter (−1, 0, 1 columns) on a dark-to-bright image gives 0 on flat areas and 27 on the edge (step 2). Libraries do not flip the filter, so it is technically cross-correlation.'),
  card('3. What is the output size of a conv layer?', '⌊(n − k + 2p) / s⌋ + 1. On 28 × 28: k = 3, p = 0 gives 26; padding 1 keeps 28 (same padding); stride 2 gives 14 (step 3). Work it layer by layer to find shape bugs before the first Linear layer.'),
  card('4. How many parameters does Conv2d(in, out, k) have?', 'out × (in × k × k + 1): one bias per filter, not per position. Conv2d(3, 16, 3) = 448; Conv2d(16, 32, 3) = 4,640. The count does not depend on the image size (step 4). Use bias=False before BatchNorm.'),
  card('5. What is the receptive field, and how do you grow it?', 'The input area one output depends on. Each extra 3 × 3 layer adds 2 to its side: 3, 5, 7 (step 4 measured 9, 25, 49 pixels). Pooling, stride and dilated convolutions grow it faster. Deep layers need large receptive fields to recognise whole objects.'),
  card('6. What does pooling do, and is a CNN shift-invariant?', 'Pooling shrinks maps without weights (max keeps the largest value per window). It gives only partial shift tolerance: moving the map 1 pixel changed the max pool output in step 5, and a 2-pixel shift cut the CNN’s accuracy from 0.985 to 0.391 (step 7). Augmentation fixes most of that.'),
  card('7. What is a 1 × 1 convolution for?', 'It mixes channels at each pixel without looking at neighbours, so it changes the channel count cheaply: 256 → 64 costs 16,448 parameters. Used in ResNet bottlenecks, Inception and MobileNet’s depthwise-separable blocks.'),
  card('8. Why do residual connections help?', 'out = x + F(x), so the gradient gets a direct path (d out / dx = 1 + dF/dx). In step 9, layer 1 of a plain 20-layer stack got a gradient of 5.18e-11; the residual version got 0.376. This is what made 50 to 150-layer ResNets trainable, and every Transformer block uses it.'),
  card('9. How do you train a good image model with little data?', 'Start from a pretrained backbone, freeze it, train a new head, then fine-tune with a small learning rate; add augmentation and weight decay. And compare with a from-scratch baseline: in step 10 transfer from a narrow base lost (0.918 against 0.944), which is negative transfer.'),
  card('10. CNN or Vision Transformer?', 'CNNs build in locality and weight sharing, so they learn well from small or medium data and run cheaply on phones. ViTs cut the image into 16 × 16 patches (a Conv2d with kernel = stride) and use attention; with very large datasets they match or beat CNNs. Many modern models mix the two.'),
];

const CNN_PRACTICE_CARDS = [
  card('1. Output sizes', 'A 32 × 32 RGB image goes through Conv2d(3, 8, 5), MaxPool2d(2), then Conv2d(8, 8, 3, stride=2, padding=1). Work out the height and width after each layer, then check with PyTorch.'),
  card('2. Count the parameters', 'Conv2d(3, 32, 5), Conv2d(32, 64, 3), and Conv2d(32, 64, 3, bias=False). Use out × (in × k × k + 1).'),
  card('3. Convolve by hand', 'Image [[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 0], [1, 0, 1, 2]], filter [[1, 0], [0, −1]], stride 1, no padding. Find the 3 × 3 output.'),
  card('4. Turn the edge detector', 'Transpose the vertical-edge filter of step 2 to get a horizontal-edge filter. Run it on the vertical-edge image and on a horizontal-edge image. What do you expect each time?'),
  card('5. Receptive field with a pool', 'For Conv(3) → Pool(2) → Conv(3), how many input pixels does one output see? Predict, then measure with the gradient trick of step 4. Why must the probe use average pooling instead of max pooling?'),
  card('6. Say it out loud', 'Explain to a friend, in two sentences and with no maths, why a CNN needs far fewer weights than a dense network for photos.', 'keep'),
];

// ---------------------------------------------------------------- data for the drawings (from the runs)
type XY = [number, number];
const IMAGE: number[][] = Array.from({ length: 6 }, () => [0, 0, 0, 9, 9, 9]);
const KERNEL: number[][] = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];
const CONV_OUT: number[][] = Array.from({ length: 4 }, () => [0, 27, 27, 0]);
const FMAP: number[][] = [[1, 3, 2, 0], [4, 6, 1, 1], [0, 2, 5, 7], [1, 1, 3, 8]];
/** load_digits().images[0], a 0, pixel values 0 to 16. */
const DIGIT: number[][] = [[0, 0, 5, 13, 9, 1, 0, 0], [0, 0, 13, 15, 10, 15, 5, 0], [0, 3, 15, 2, 0, 11, 8, 0], [0, 4, 12, 0, 0, 8, 8, 0], [0, 5, 8, 0, 0, 9, 8, 0], [0, 4, 11, 0, 1, 12, 7, 0], [0, 2, 14, 5, 10, 12, 0, 0], [0, 0, 6, 13, 10, 0, 0, 0]];

// ---------------------------------------------------------------- views
/** A grid of numbers as a table, with row and column numbers. */
const grid = (title: string, vals: number[][], tone: (i: number, j: number) => Tone = () => '', caption?: string, sub?: string) =>
  table({ title, sub, cols: vals[0].map((_, j) => String(j)), rows: vals, cellTone: tone, lead: (i) => String(i), caption });
/** The 2×2 pooling window a cell of FMAP falls in. */
const win = (i: number, j: number): Tone => (['a', 'b', 'hot', 'keep'] as Tone[])[(i >> 1) * 2 + (j >> 1)];

/** A line chart over named x positions. */
function lineChart(o: { cats: string[]; series: { name: string; vals: number[]; tone: Tone; dash?: boolean; dy?: number }[]; y: XY; yStep: number; w: number; h: number; xLabel: string; title?: string; caption?: string; digits?: number }): string {
  const L = 44, R = 110, T = 12, B = 38, n = o.cats.length;
  const px = (i: number) => L + 16 + (i * (o.w - L - R - 32)) / (n - 1);
  const py = (v: number) => T + ((o.y[1] - v) / (o.y[1] - o.y[0])) * (o.h - T - B);
  let g = '';
  for (let v = o.y[0]; v <= o.y[1] + 1e-9; v += o.yStep) {
    g += `<line class="grid" x1="${L}" y1="${py(v)}" x2="${o.w - R + 10}" y2="${py(v)}"/><text class="tk" style="text-anchor:end" x="${L - 6}" y="${py(v)}">${v.toFixed(o.digits ?? 1)}</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${o.w - R + 10}" y2="${py(o.y[0])}"/><line class="ax" x1="${L}" y1="${py(o.y[0])}" x2="${L}" y2="${T}"/>`;
  o.cats.forEach((c, i) => { g += `<text class="tk" x="${px(i)}" y="${o.h - B + 13}">${c}</text>`; });
  g += `<text class="tk" style="font-weight:600" x="${(L + o.w - R) / 2}" y="${o.h - 8}">${o.xLabel}</text>`;
  o.series.forEach((s) => {
    g += `<polyline class="cv t-${s.tone}${s.dash ? ' dash' : ''}" points="${s.vals.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ')}"/>`;
    s.vals.forEach((v, i) => { g += `<circle class="pp t-${s.tone}" cx="${px(i).toFixed(1)}" cy="${py(v).toFixed(1)}" r="3.5"/>`; });
    g += `<text class="lb t-${s.tone}" x="${px(n - 1) + 9}" y="${py(s.vals[n - 1]) + (s.dy ?? 0)}">${s.name}</text>`;
  });
  return `<figure class="plane">${o.title ? `<figcaption><b>${o.title}</b></figcaption>` : ''}
    <svg viewBox="0 0 ${o.w} ${o.h}" width="${o.w}" height="${o.h}" role="img">${g}</svg>
    ${o.caption ? `<p class="cap">${o.caption}</p>` : ''}</figure>`;
}

const SHIFT_CNN = [0.985, 0.691, 0.391], SHIFT_MLP = [0.974, 0.476, 0.126], SHIFT_AUG = [0.970, 0.969, 0.978];

/** The residual block of part 9: two convolutions and a skip connection. */
const residualGraph = () => graph({
  w: 580, h: 190, r: 20, title: 'a residual block', caption: 'The block learns only a correction to x; the identity path carries x (and its gradient) straight through.',
  nodes: [
    { id: 'x', x: 36, y: 130, label: 'x' },
    { id: 'c1', x: 140, y: 130, box: 92, label: 'conv 3×3', tone: 'b' },
    { id: 'r', x: 245, y: 130, box: 64, label: 'ReLU', tone: 'b' },
    { id: 'c2', x: 350, y: 130, box: 92, label: 'conv 3×3', tone: 'b' },
    { id: 'p', x: 448, y: 130, label: '+', tone: 'hot' },
    { id: 'o', x: 535, y: 130, box: 64, label: 'ReLU', tone: 'keep' },
    { id: 's', x: 245, y: 40, box: 150, label: 'identity: x', tone: 'keep' },
  ],
  edges: [
    { from: 'x', to: 'c1', dir: true }, { from: 'c1', to: 'r', dir: true }, { from: 'r', to: 'c2', dir: true },
    { from: 'c2', to: 'p', dir: true, label: 'F(x)' }, { from: 'p', to: 'o', dir: true },
    { from: 'x', to: 's', tone: 'keep' }, { from: 's', to: 'p', dir: true, tone: 'keep', label: 'x' },
  ],
});

export const lesson: Lesson = {
  id: '06-cnns',
  code,
  factsTitle: 'The CNN',
  factsFoot: 'Slide a small filter, share its weights everywhere, shrink the map, repeat; then a small dense head decides.',
  steps: [
  {
    label: 'Images',
    title: 'Why a dense layer cannot take a photo',
    kind: 'Concept',
    body: [
      'To a network, a colour photo is a <strong>tensor</strong> of numbers with shape <code>(batch, channels, height, width)</code>: one 224 × 224 photo is 1 × 3 × 224 × 224, which is <strong>150,528</strong> numbers (red, green and blue for every pixel).',
      'A dense layer (Neural Networks lesson) connects every input to every neuron. With 1,000 neurons that is <strong>150,529,000</strong> weights for the first layer alone: slow, memory-hungry, and so many weights that it would overfit almost any dataset. It also throws away the layout: pixel (10, 10) and pixel (10, 11) are just two unrelated inputs.',
      'A <strong>convolutional layer</strong> uses two ideas instead. <strong>Local connections</strong>: each output looks only at a small patch, say 3 × 3. <strong>Weight sharing</strong>: the same small filter slides over the whole image. The layer below has 64 filters of 3 × 3 × 3 and only <strong>1,792</strong> parameters, yet it produces 64 full-size maps (1 × 64 × 224 × 224).',
    ],
    example: { title: 'Count both layers', steps: [
      'Dense: 150,528 inputs × 1,000 neurons = 150,528,000 weights, + 1,000 biases = <strong>150,529,000</strong>.',
      'Conv: one filter is 3 × 3 × 3 = 27 weights + 1 bias = 28.',
      '64 filters × 28 = <strong>1,792</strong>, about 84,000 times fewer.',
      'The conv count does not depend on the image size: the same 1,792 work on a 32 × 32 or a 1,024 × 1,024 image.',
    ] },
    note: { title: 'In AI', text: 'PyTorch puts channels first (N, C, H, W); TensorFlow and most image files put them last (H, W, C). Mixing the two up is one of the most common shape bugs; the PyTorch and TensorFlow lessons come back to it.' },
    plain: [
      { term: 'tensor', means: 'An array with any number of axes; an image batch has four.', everyday: 'A stack of spreadsheets, one per colour, one stack per photo.', ai: 'Everything a network reads and writes is a tensor.' },
      { term: 'channel', means: 'One layer of an image or feature map, such as the red values.', everyday: 'One colour plate in a printing press.', ai: 'Input images have 3; inside a CNN there are often 64 to 2,048.' },
      { term: 'weight sharing', means: 'Using the same filter weights at every position.', everyday: 'One stamp pressed all over a page instead of a different stamp for every spot.', ai: 'The reason CNNs need so few parameters and find a pattern wherever it is.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Image tensor', value: '1 × 3 × 224 × 224' },
      { label: 'Dense to 1,000', value: '150,529,000' },
      { label: 'Conv, 64 filters', value: '1,792', hot: true },
      { label: 'Conv output', value: '1 × 64 × 224 × 224' },
    ],
    view: () => row(
      table({ title: 'first layer for a 224 × 224 photo', cols: ['layer', 'parameters', 'sees'],
        rows: [['dense, 1,000 neurons', '150,529,000', 'every pixel at once'], ['conv, 64 filters 3×3', '1,792', 'a 3 × 3 patch, everywhere']],
        rowTone: (i) => (i ? 'keep' : 'drop') }),
      col(codeBox(PY_WHY, 'python', 'why_conv.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Convolution',
    title: 'Convolution by hand: a filter that finds vertical edges',
    kind: 'Step',
    body: [
      'A <strong>convolution</strong> slides a small grid of weights, the <strong>filter</strong> (or kernel), over the image. At each position it multiplies the filter by the patch under it, element by element, and adds everything up into one output number.',
      'The image here is dark on the left (0) and bright on the right (9). The filter has −1 on its left column and +1 on its right: it answers “how much brighter is the right side of this patch than the left?”. Where the patch is all dark or all bright the answer is 0; where it straddles the edge it is <strong>27</strong>. The output is a <strong>feature map</strong>: a map of where vertical edges are.',
      'A 6 × 6 image and a 3 × 3 filter give a 4 × 4 output, because the filter fits in 4 positions across and 4 down. The loop by hand and <code>F.conv2d</code> agree exactly. In a CNN nobody designs these filters: they start random and training learns them, and the first layer of a trained image model really does end up with edge and colour detectors like this one.',
    ],
    example: { title: 'The output at row 0, column 1', steps: [
      'The patch covers rows 0 to 2 and columns 1 to 3; each of its rows is 0, 0, 9.',
      'One row times the filter row (−1, 0, 1): 0 × (−1) + 0 × 0 + 9 × 1 = 9.',
      'Three rows: 9 + 9 + 9 = <strong>27</strong>.',
      'At column 0 the patch is all 0s, so the output is 0: no edge there.',
    ] },
    note: { title: 'Watch out', text: 'Deep learning libraries do not flip the filter, so strictly they compute cross-correlation, not the convolution of a maths textbook. Since the filter is learned, nothing changes in practice, but it is a favourite trick question.' },
    plain: [
      { term: 'filter (kernel)', means: 'A small grid of learned weights slid across the input.', everyday: 'A stencil you move across a page, checking how well each spot matches it.', ai: 'Early filters find edges and colours; deeper ones find eyes, wheels, letters.' },
      { term: 'feature map', means: 'The grid of outputs one filter produces.', everyday: 'A heat map of where the stencil matched.', ai: 'A conv layer with 64 filters outputs 64 feature maps.' },
      { term: 'convolution', means: 'Multiply a filter by each patch of the input and sum, at every position.', everyday: 'Running a magnifying glass over a photo in a fixed pattern.', ai: 'The core operation of CNNs, also used on audio (1D) and video (3D).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Image', value: '6 × 6' },
      { label: 'Filter', value: '3 × 3, vertical edge' },
      { label: 'Output', value: '4 × 4' },
      { label: 'On the edge', value: '27', hot: true },
    ],
    view: () => row(
      col(
        grid('image', IMAGE, (i, j) => (i <= 2 && j >= 1 && j <= 3 ? 'hot' : IMAGE[i][j] ? 'b' : ''), undefined, 'patch (0, 1) in orange'),
        grid('filter', KERNEL, (_, j) => (j === 0 ? 'drop' : j === 2 ? 'keep' : '')),
      ),
      col(
        grid('feature map', CONV_OUT, (i, j) => (i === 0 && j === 1 ? 'hot' : CONV_OUT[i][j] ? 'keep' : ''), 'High where the filter straddles the edge, 0 elsewhere.'),
        codeBox(PY_CONV, 'python', 'conv_by_hand.py'),
        output(OUT_CONV, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Padding & stride',
    title: 'Output size: kernel, padding and stride',
    kind: 'Step',
    body: [
      'Three settings fix the size of a feature map. The <strong>kernel size</strong> k: a bigger filter fits in fewer places. <strong>Padding</strong> p: a border of zeros around the input, so the filter can sit on the edge pixels too. <strong>Stride</strong> s: how many pixels the filter jumps each time.',
      'One formula covers every case: <strong>out = ⌊(n − k + 2p) / s⌋ + 1</strong>. On a 28 × 28 input: a 3 × 3 filter with no padding gives 26; with padding 1 it stays 28 (“same” padding: p = (k − 1) / 2 for odd k); stride 2 halves the size to 14.',
      'Every row below was checked against a real <code>nn.Conv2d</code>. When a network will not run because shapes do not match, this formula, worked layer by layer, is almost always how you find the bug.',
    ],
    example: { title: 'k = 3, p = 1, s = 2 on 28 × 28', steps: [
      'n − k + 2p = 28 − 3 + 2 = 27.',
      '27 / 2 = 13.5, rounded down to 13.',
      '13 + 1 = <strong>14</strong>.',
      'So stride 2 roughly halves the height and width, which is how CNNs shrink an image step by step.',
    ] },
    note: { title: 'Watch out', text: 'The rounding down means some pixels at the right or bottom edge can be skipped when (n − k + 2p) is not divisible by s. With odd input sizes, check the shapes rather than assuming a clean half.' },
    plain: [
      { term: 'padding', means: 'Zeros added around the input’s border.', everyday: 'A frame around a photo, so a stamp can cover its edges.', ai: '“Same” padding keeps the height and width unchanged.' },
      { term: 'stride', means: 'How far the filter moves between positions.', everyday: 'Reading every other word instead of every word.', ai: 'Stride 2 halves each side, a cheap way to shrink feature maps.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Formula', value: '⌊(n − k + 2p) / s⌋ + 1', hot: true },
      { label: 'k3, p0, s1', value: '28 → 26' },
      { label: '“Same” k3, p1', value: '28 → 28' },
      { label: 'Stride 2', value: '28 → 14' },
    ],
    view: () => row(
      table({ title: 'a 28 × 28 input through one conv', cols: ['k', 'p', 's', '(n − k + 2p) / s + 1', 'out'],
        rows: [[3, 0, 1, '25 / 1 + 1', 26], [3, 1, 1, '27 / 1 + 1', 28], [5, 2, 1, '27 / 1 + 1', 28], [3, 1, 2, '⌊27 / 2⌋ + 1', 14], [7, 3, 2, '⌊27 / 2⌋ + 1', 14]],
        colTone: (j) => (j === 4 ? 'keep' : ''), rowTone: (i) => (i >= 3 ? 'b' : '') }),
      col(codeBox(PY_SIZE, 'python', 'output_size.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i >= 3 ? 'b' : '') })),
    ),
  },
  {
    label: 'Channels',
    title: 'Channels, filters, parameters and the receptive field',
    kind: 'Concept',
    body: [
      'Real inputs have several channels, so a filter is a small <strong>block</strong>: for an RGB image, 3 × 3 × 3. It still gives one number per position, summing over all input channels. A layer has many filters, and each makes one output channel. So <code>nn.Conv2d(3, 16, 3)</code> stores weights of shape <strong>(16, 3, 3, 3)</strong>: 16 filters × 3 input channels × 3 × 3.',
      'Parameters = <strong>out_channels × (in_channels × k × k + 1)</strong>: 16 × (27 + 1) = 448, then 32 × (16 × 9 + 1) = 4,640 for the next layer. A <strong>1 × 1 convolution</strong> looks at one pixel but mixes all its channels: 256 → 64 channels costs 16,448 parameters and is the cheap way modern networks shrink or widen the channel count.',
      'Stacking layers widens what each output can see, its <strong>receptive field</strong>. One 3 × 3 layer sees 9 pixels; two see a 5 × 5 area (25); three see 7 × 7 (49). The code measures this with backpropagation: only input pixels that affect the output get a non-zero gradient. That is how deep layers come to respond to whole objects, not just edges.',
    ],
    example: { title: 'Two stacked 3 × 3 convolutions', steps: [
      'An output pixel of layer 2 reads a 3 × 3 patch of layer 1.',
      'Each of those 9 layer-1 pixels read their own 3 × 3 patch of the image.',
      'Together the patches cover 5 × 5 = <strong>25</strong> image pixels.',
      'Each extra 3 × 3 layer adds 2 to the side: 3, 5, 7. VGG used this to replace big filters with stacks of 3 × 3 ones.',
    ] },
    note: { title: 'In AI', text: 'The same counting rule applies everywhere: interviewers love “how many parameters does this layer have?”. Bias is one per filter, not per position, and it is often turned off (bias=False) when a BatchNorm layer follows, since BatchNorm adds its own shift.' },
    plain: [
      { term: 'out_channels', means: 'The number of filters in a layer, so the number of feature maps it outputs.', everyday: 'How many different stencils you try at each spot.', ai: 'Grows with depth, often 64 → 128 → 256 → 512.' },
      { term: 'receptive field', means: 'The area of the input image that one output value depends on.', everyday: 'How much of the scene one security camera can see.', ai: 'Deep layers have large receptive fields and recognise whole objects.' },
      { term: '1 × 1 convolution', means: 'A filter one pixel wide that mixes channels at each position.', everyday: 'Blending the colour plates at each dot, without looking at the neighbours.', ai: 'Used in ResNet bottlenecks and Inception to change channel counts cheaply.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Conv2d(3, 16, 3)', value: '448', hint: '16 × (27 + 1)' },
      { label: 'Conv2d(16, 32, 3)', value: '4,640' },
      { label: '1×1, 256 → 64', value: '16,448' },
      { label: 'Receptive field', value: '3 layers → 7 × 7', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'parameters = out × (in × k × k + 1)', cols: ['layer', 'weight shape', 'parameters'],
          rows: [['Conv2d(3, 16, 3)', '16 × 3 × 3 × 3', '448'], ['Conv2d(16, 32, 3)', '32 × 16 × 3 × 3', '4,640'], ['Conv2d(256, 64, 1)', '64 × 256 × 1 × 1', '16,448']],
          colTone: (j) => (j === 2 ? 'keep' : '') }),
        table({ title: 'receptive field of stacked 3 × 3 layers', cols: ['layers', 'area', 'pixels'],
          rows: [[1, '3 × 3', 9], [2, '5 × 5', 25], [3, '7 × 7', 49]], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      ),
      col(codeBox(PY_CHAN, 'python', 'channels.py'), output(OUT_CHAN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i >= 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Pooling',
    title: 'Pooling: shrink the map, keep the strongest signal',
    kind: 'Step',
    body: [
      '<strong>Pooling</strong> shrinks a feature map with no weights at all. <strong>Max pooling</strong> with a 2 × 2 window keeps the largest value in each window, so a 4 × 4 map becomes 2 × 2: [[6, 2], [2, 8]]. <strong>Average pooling</strong> keeps the mean: [[3.5, 1], [1, 5.75]]. <strong>Global average pooling</strong> squeezes a whole map to one number (2.8125), and most modern CNNs use it just before the final dense layer.',
      'Why shrink? Smaller maps mean less compute in later layers, and each later filter then covers a bigger part of the image. Max pooling also says “this feature was somewhere in this window”, which forgives small shifts.',
      'But only small ones. Shifting the map one pixel right moves the 6 into a different window, and the pooled output changes from [[6, 2], [2, 8]] to [[4, 6], [8, 5]]. CNNs are <em>not</em> fully shift-invariant; step 7 measures what that costs.',
    ],
    example: { title: 'Max pool, window by window', steps: [
      'Top-left window 1, 3, 4, 6 → <strong>6</strong>.',
      'Top-right window 2, 0, 1, 1 → 2.',
      'Bottom-left window 0, 2, 1, 1 → 2.',
      'Bottom-right window 5, 7, 3, 8 → <strong>8</strong>. Average pooling of the same window: (5 + 7 + 3 + 8) / 4 = 5.75.',
    ] },
    note: { title: 'In AI', text: 'Many newer networks replace pooling with stride-2 convolutions, which learn how to shrink. Global average pooling stayed: it makes the head independent of the input size and has no weights to overfit.' },
    plain: [
      { term: 'max pooling', means: 'Keep the largest value in each small window.', everyday: 'Reporting only the loudest voice in each group of four.', ai: 'Halves the height and width; no learned weights.' },
      { term: 'global average pooling', means: 'Average each whole feature map down to one number.', everyday: 'Giving each class one overall grade instead of every test score.', ai: 'Turns (C, H, W) into a vector of C numbers for the final layer.' },
      { term: 'shift invariance', means: 'Giving the same answer when the input moves a little.', everyday: 'Recognising a friend whether they stand left or right in the photo.', ai: 'CNNs have some of it, not all; augmentation adds more (step 8).' },
    ],
    lines: part(5),
    facts: [
      { label: 'Max pool 2×2', value: '[[6, 2], [2, 8]]', hot: true },
      { label: 'Avg pool 2×2', value: '[[3.5, 1], [1, 5.75]]' },
      { label: 'Global average', value: '2.8125' },
      { label: 'Shifted 1 px', value: '[[4, 6], [8, 5]]' },
    ],
    view: () => row(
      col(
        grid('feature map, one colour per 2 × 2 window', FMAP, win),
        table({ title: 'max pool 2 × 2', cols: ['0', '1'], rows: [[6, 2], [2, 8]], cellTone: (i, j) => win(i * 2, j * 2) }),
        table({ title: 'average pool 2 × 2', cols: ['0', '1'], rows: [[3.5, 1], [1, 5.75]], cellTone: (i, j) => win(i * 2, j * 2) }),
      ),
      col(codeBox(PY_POOL, 'python', 'pooling.py'), output(OUT_POOL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'A small CNN',
    title: 'A small CNN against an MLP on handwritten digits',
    kind: 'Step',
    body: [
      'Scikit-learn ships 1,797 handwritten digits, each 8 × 8 pixels with values 0 to 16. Divide by 16, add a channel axis with <code>unsqueeze(1)</code>, and they are a (1797, 1, 8, 8) tensor, ready for <code>nn.Conv2d</code>.',
      'The CNN is the classic pattern: <strong>[conv → ReLU → pool] twice, then flatten and one dense layer</strong>. The shapes go 1 × 8 × 8 → 16 × 8 × 8 → 16 × 4 × 4 → 32 × 4 × 4 → 32 × 2 × 2 → 128 → 10 scores. The MLP is built to have almost the same number of parameters (6,010 against 6,090), so the comparison is fair.',
      'Both are trained the same way: Adam, learning rate 0.01, batches of 32, 30 epochs, cross-entropy loss. On the 30% test set the CNN gets <strong>0.985</strong> and the MLP 0.974. On 8 × 8 images the gap is small; on real photos it is huge, because there the MLP’s weight count explodes (step 1) and the CNN’s does not.',
    ],
    example: { title: 'Follow one image through the layers', steps: [
      'Conv2d(1, 16, 3, padding=1): 16 filters, same padding → 16 × 8 × 8.',
      'MaxPool2d(2) → 16 × 4 × 4. Second conv → 32 × 4 × 4; pool → 32 × 2 × 2.',
      'Flatten: 32 × 2 × 2 = 128 numbers. Linear(128, 10) → 10 scores, one per digit.',
      'Parameters: 160 + 4,640 + 1,290 = <strong>6,090</strong>.',
    ] },
    note: { title: 'Watch out', text: 'The input to the first Linear layer must match the flattened size (here 128). If you change the image size or add a pool, it changes; printing the shape after each layer, as the code does, finds the number for you. nn.LazyLinear can also infer it.' },
    plain: [
      { term: 'flatten', means: 'Turn a (C, H, W) block into one long vector.', everyday: 'Reading a grid of numbers row by row into one line.', ai: 'Joins the convolutional part to the dense head.' },
      { term: 'backbone and head', means: 'The conv layers that find features, and the small layers on top that decide.', everyday: 'The eyes that look, and the judge who names what was seen.', ai: 'Transfer learning keeps the backbone and swaps the head (step 10).' },
      { term: 'BatchNorm', means: 'A layer that rescales each channel to mean 0 and spread 1 over the batch, then learns a scale and shift.', everyday: 'Re-centring every exam’s marks before comparing them.', ai: 'Placed after convs in most CNNs; it trains faster and tolerates higher learning rates.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Images', value: '1,797 × 8 × 8' },
      { label: 'CNN parameters', value: '6,090' },
      { label: 'CNN test accuracy', value: '0.985', hot: true },
      { label: 'MLP (6,010 params)', value: '0.974' },
    ],
    view: () => row(
      col(
        grid('one digit (a 0), values 0 to 16', DIGIT, (i, j) => (DIGIT[i][j] >= 8 ? 'b' : DIGIT[i][j] ? 'a' : '')),
        table({ title: 'shapes through the CNN', cols: ['layer', 'output', 'parameters'],
          rows: [['Conv2d 1→16', '16 × 8 × 8', 160], ['MaxPool2d', '16 × 4 × 4', 0], ['Conv2d 16→32', '32 × 4 × 4', '4,640'], ['MaxPool2d', '32 × 2 × 2', 0], ['Linear 128→10', '10', '1,290']],
          rowTone: (i) => (i === 4 ? 'keep' : '') }),
      ),
      col(codeBox(PY_DIGITS, 'python', 'digits_cnn.py'), output(OUT_DIGITS, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Shifts',
    title: 'Move the digits one pixel: how robust is each model?',
    kind: 'Step',
    body: [
      'Real photos are never framed exactly like the training set. To test that, every test digit is moved 1 or 2 pixels to the right (the empty column is filled with 0). On an 8 × 8 image, 2 pixels is a quarter of the width.',
      'The MLP collapses: <strong>0.974 → 0.476 → 0.126</strong>, barely better than guessing one of ten. It learned “ink at input 27 means a 3”, and after a shift the ink is at different inputs. The CNN holds up better, <strong>0.985 → 0.691 → 0.391</strong>, because its filters find the same strokes anywhere, but the pooling and the dense head still care where things are.',
      'This is the CNN’s <strong>inductive bias</strong>: the assumption, built into the architecture, that a pattern means the same thing wherever it appears. It helps a lot, but it does not make a model shift-proof. The fix for the rest is in the data, next step.',
    ],
    example: { title: 'Read the chart', steps: [
      'At 0 px both models are near 0.98: on framed digits they look equally good.',
      'At 1 px the MLP loses half its accuracy; the CNN about a third.',
      'At 2 px the MLP is at 0.126, close to the 0.1 of random guessing.',
      'A test set framed like the training set would never have shown this weakness.',
    ] },
    note: { title: 'Watch out', text: 'A model can score well on a test set that comes from the same source as its training data and still fail on slightly different real inputs (distribution shift). Testing on shifted, cropped or differently lit copies is a cheap check before deployment.' },
    plain: [
      { term: 'inductive bias', means: 'An assumption built into a model that guides what it learns easily.', everyday: 'A detective who assumes the same fingerprint means the same person, wherever it is found.', ai: 'CNNs assume locality and weight sharing; Transformers assume much less and need more data.' },
      { term: 'distribution shift', means: 'Real inputs differ from the training data in some systematic way.', everyday: 'Practising driving in sunshine, then driving in snow.', ai: 'The usual reason a model that tested well does badly in production.' },
    ],
    lines: part(7),
    facts: [
      { label: 'MLP at 2 px', value: '0.126', hint: 'near random' },
      { label: 'CNN at 2 px', value: '0.391', hot: true },
      { label: 'CNN at 0 px', value: '0.985' },
      { label: 'Random guess', value: '0.1' },
    ],
    view: () => row(
      lineChart({ w: 430, h: 290, cats: ['0 px', '1 px', '2 px'], y: [0, 1], yStep: 0.2, xLabel: 'test digits shifted right by', title: 'test accuracy when the digits move',
        series: [{ name: 'CNN', vals: SHIFT_CNN, tone: 'keep' }, { name: 'MLP', vals: SHIFT_MLP, tone: 'drop' }] }),
      col(codeBox(PY_SHIFT, 'python', 'shift_test.py'), output(OUT_SHIFT, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Augmentation',
    title: 'Data augmentation: teach the shift instead of hoping for it',
    kind: 'Step',
    body: [
      '<strong>Data augmentation</strong> makes new training images from old ones by changes that keep the label: shift, crop, flip, rotate a little, change the brightness. Here every training batch is moved by a random −2 to +2 pixels before the forward pass, so the model never sees exactly the same picture twice.',
      'The same CNN, trained the same way, now scores <strong>0.970, 0.969 and 0.978</strong> on test digits shifted 0, 1 and 2 pixels, where the plain CNN fell to 0.391. It costs a little on perfectly framed digits (0.970 against 0.985), the usual trade: a slightly harder training task for a much more robust model.',
      'Augment only the training data, never the validation or test set, and only with changes that really keep the label. A horizontal flip is fine for cats; for digits it would turn a 2 into something that is no digit at all.',
    ],
    example: { title: 'What one epoch looks like', steps: [
      '1,257 training digits in batches of 32: about 40 batches.',
      'Each batch draws its own shift, for example −1, then +2, then 0.',
      'Over 30 epochs the model sees each digit in many positions.',
      'The test set stays untouched, so the scores are honest.',
    ] },
    note: { title: 'In AI', text: 'Torchvision’s transforms (RandomResizedCrop, RandomHorizontalFlip, ColorJitter) are the standard image augmentations. Augmentation is also how small datasets are stretched when fine-tuning, and text models use their own versions, such as rewording or back-translation.' },
    plain: [
      { term: 'data augmentation', means: 'Training on modified copies of the data that keep the label.', everyday: 'Practising a song in different keys so you can sing it in any.', ai: 'One of the cheapest and strongest regularisers for image models.' },
      { term: 'regulariser', means: 'Anything that stops a model from fitting the training data too exactly.', everyday: 'Studying ideas, not memorising last year’s answers.', ai: 'Augmentation, dropout, weight decay and early stopping are all regularisers.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Shift range', value: '−2 … +2 px' },
      { label: 'Plain CNN, 2 px', value: '0.391' },
      { label: 'Augmented, 2 px', value: '0.978', hot: true },
      { label: 'Augmented, 0 px', value: '0.970', hint: 'small cost' },
    ],
    view: () => row(
      lineChart({ w: 450, h: 290, cats: ['0 px', '1 px', '2 px'], y: [0, 1], yStep: 0.2, xLabel: 'test digits shifted right by', title: 'augmentation closes the gap',
        series: [{ name: 'augmented CNN', vals: SHIFT_AUG, tone: 'keep', dy: -8 }, { name: 'plain CNN', vals: SHIFT_CNN, tone: 'b', dash: true }, { name: 'MLP', vals: SHIFT_MLP, tone: 'drop', dash: true }] }),
      col(codeBox(PY_AUG, 'python', 'augment.py'), output(OUT_AUG, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'ResNet',
    title: 'Going deep: residual connections keep the gradient alive',
    kind: 'Concept',
    body: [
      'Deeper networks see more, so why not stack 100 conv layers? Because of <strong>vanishing gradients</strong> (Neural Networks lesson): backpropagation multiplies one factor per layer, and through a plain stack of 20 conv + ReLU layers the gradient that reaches layer 1 is <strong>5.18 × 10⁻¹¹</strong>. Layer 1 effectively stops learning.',
      'A <strong>residual connection</strong> (ResNet, 2015) adds the block’s input to its output: <code>out = relu(x + F(x))</code>. The block only has to learn a correction F(x), and if it has nothing useful to add it can learn F ≈ 0 and pass x straight on. On the way back, the gradient has a direct path through every “+”. Ten residual blocks, the same 20 conv layers, deliver a gradient of <strong>0.376</strong> to layer 1: several billion times larger.',
      'That one idea let networks go from about 20 layers to over 150. A short history worth knowing for interviews: <strong>LeNet-5</strong> (1998, about 60 thousand parameters, digits); <strong>AlexNet</strong> (2012, about 60 million, won ImageNet with ReLU, dropout and GPUs); <strong>VGG-16</strong> (2014, about 138 million, only 3 × 3 filters); <strong>ResNet-50</strong> (2015, about 25.6 million, residual blocks, global average pooling).',
    ],
    example: { title: 'Why “+ x” helps the gradient', steps: [
      'out = x + F(x).',
      'd out / d x = 1 + dF/dx.',
      'Even when dF/dx is tiny, the 1 is still there, so the gradient passes through.',
      'In a plain stack there is no 1: tiny factors multiply into almost nothing (5.18e-11).',
    ] },
    note: { title: 'In AI', text: 'Every Transformer block uses the same trick: x + Attention(x), then x + MLP(x). Without residual connections, the 96 blocks of GPT-3 could not be trained. Parameter counts are the commonly quoted ones from the original papers.' },
    plain: [
      { term: 'residual (skip) connection', means: 'Adding a block’s input to its output.', everyday: 'Editing a draft by writing changes in the margin instead of rewriting it from scratch.', ai: 'In ResNets and in every Transformer block.' },
      { term: 'vanishing gradient', means: 'The gradient shrinks layer by layer until early layers barely learn.', everyday: 'A whisper passed along 20 people, fading at each step.', ai: 'Residual connections, ReLU and normalisation are the standard fixes.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Plain, 20 layers', value: '5.18e-11' },
      { label: 'Residual, 20 layers', value: '0.376', hot: true },
      { label: 'ResNet-50', value: '≈ 25.6 million params' },
      { label: 'VGG-16', value: '≈ 138 million params' },
    ],
    view: () => row(
      col(
        residualGraph(),
        table({ title: 'four CNNs every interviewer knows', cols: ['year', 'parameters', 'known for'],
          rows: [[1998, '≈ 60 thousand', 'first practical CNN, digits'], [2012, '≈ 60 million', 'ReLU, dropout, GPUs'], [2014, '≈ 138 million', 'only 3 × 3 filters'], [2015, '≈ 25.6 million', 'residual connections']],
          lead: (i) => ['LeNet-5', 'AlexNet', 'VGG-16', 'ResNet-50'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      ),
      col(codeBox(PY_RES, 'python', 'residual.py'), output(OUT_RES, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Transfer',
    title: 'Transfer learning: reuse a trained backbone, and check that it helps',
    kind: 'Step',
    body: [
      '<strong>Transfer learning</strong> starts from a network already trained on a big dataset and reuses its feature-finding layers for a new task. The recipe: load the trained model, <strong>freeze</strong> the backbone (<code>requires_grad = False</code>), replace the head with a fresh layer for your classes, and train only the head. Later you can <strong>fine-tune</strong>: unfreeze some or all layers and train on with a small learning rate.',
      'Here the CNN is trained on digits 0 to 4, frozen, and given a new head for digits 5 to 9 with only <strong>50</strong> training images. Only 1,290 of the 6,090 parameters still train. The result is honest, not flattering: frozen features score <strong>0.918</strong> on the new digits, while a CNN trained from scratch on the same 50 images scores <strong>0.944</strong>.',
      'Why did transfer lose? Features learned from five classes of 8 × 8 digits are too narrow to help much, and this task is easy enough to learn from scratch. Transfer pays off when the pretraining data is far bigger and broader than yours, such as ImageNet’s 1.28 million photos in 1,000 classes, and your own data is small. Always compare against a from-scratch baseline: when transfer makes things worse it is called <strong>negative transfer</strong>.',
    ],
    example: { title: 'The four lines that do it', steps: [
      'Train or load the base model.',
      '<code>for p in base.parameters(): p.requires_grad = False</code>.',
      '<code>base[-1] = nn.Linear(128, 10)</code>: a new head, trainable by default.',
      'Give the optimizer only the head’s parameters, train, then compare with a model trained from scratch.',
    ] },
    note: { title: 'In AI', text: 'With torchvision you would write resnet18(weights="IMAGENET1K_V1") and replace model.fc. Fine-tuning an LLM follows the same idea at a larger scale, and LoRA (Fine-tuning lesson) is a way to train only small added matrices while the base stays frozen.' },
    plain: [
      { term: 'transfer learning', means: 'Starting a new task from a model trained on another.', everyday: 'A pianist learning the organ faster than a beginner.', ai: 'The default for images and text: start from a pretrained model.' },
      { term: 'freeze', means: 'Stop training some layers by turning off their gradients.', everyday: 'Locking the parts of a recipe that already work.', ai: 'requires_grad = False in PyTorch; fewer parameters, faster training.' },
      { term: 'fine-tuning', means: 'Continuing to train a pretrained model, usually all or most of it, with a small learning rate.', everyday: 'Adjusting a tailored suit rather than sewing a new one.', ai: 'How base LLMs become chat or domain models.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Pretrained on', value: 'digits 0 to 4' },
      { label: 'Trainable after freezing', value: '1,290 of 6,090' },
      { label: 'Frozen features', value: '0.918' },
      { label: 'From scratch', value: '0.944', hot: true },
    ],
    view: () => row(
      table({ title: 'new task: digits 5 to 9 from 50 images', cols: ['trains', 'test accuracy'],
        rows: [['all 6,090 parameters', '0.944'], ['the head: 1,290', '0.918']],
        lead: (i) => ['from scratch', 'frozen backbone'][i], rowTone: (i) => (i === 0 ? 'keep' : 'b'),
        caption: 'Here transfer did not help: the base learned from too little, too narrow data. Check, do not assume.' }),
      col(codeBox(PY_TRANSFER, 'python', 'transfer.py'), output(OUT_TRANSFER, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'In AI',
    title: 'From filters to tokens: CNNs inside today’s AI',
    kind: 'Why it matters',
    body: [
      'Vision Transformers (ViT) and the image side of multimodal LLMs start with a convolution too. A <strong>patch embedding</strong> is a Conv2d whose kernel size equals its stride, here 16: it cuts a 224 × 224 photo into 14 × 14 = <strong>196</strong> non-overlapping patches and turns each into a vector of 768 numbers. Flatten and transpose, and the photo is a sequence of 196 tokens, exactly what a Transformer reads.',
      'That layer has <strong>590,592</strong> parameters: 768 filters × (3 × 16 × 16 + 1). From there on, attention (Transformers lesson) lets every patch look at every other patch, a much weaker inductive bias than a CNN’s. That is why ViTs need more data than CNNs to beat them, and why CNNs are still the usual choice for small datasets and for phones.',
      'CNNs are still everywhere: object detectors such as YOLO, the U-Net denoiser in Stable Diffusion 1 and 2 (convolutions mixed with attention), medical image segmentation, and the two 1D convolutions at the front of Whisper’s audio encoder. Whatever the model, the questions in this lesson (shapes, parameter counts, receptive field, augmentation, residuals) come up again.',
    ],
    example: { title: 'Count the patch embedding', steps: [
      'One filter: 3 channels × 16 × 16 = 768 weights, + 1 bias = 769.',
      '768 filters × 769 = <strong>590,592</strong>.',
      'Output (1, 768, 14, 14): 224 / 16 = 14 patches per side.',
      'flatten(2).transpose(1, 2) → (1, 196, 768): 196 tokens of size 768.',
    ] },
    note: { title: 'In AI', text: 'ViT-Base uses 16 × 16 patches and 768-dimensional tokens (the “An Image is Worth 16x16 Words” paper, 2020). CLIP, which links images and text, was released with both ResNet and ViT image encoders.' },
    plain: [
      { term: 'patch embedding', means: 'Cutting an image into squares and turning each into a vector.', everyday: 'Cutting a poster into tiles and describing each tile in a fixed-length note.', ai: 'The first layer of ViT and of many multimodal LLMs.' },
      { term: 'Vision Transformer (ViT)', means: 'A Transformer that reads an image as a sequence of patch tokens.', everyday: 'Reading a comic panel by panel instead of scanning with a magnifier.', ai: 'Beats CNNs when trained on very large datasets.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Patch size', value: '16 × 16' },
      { label: 'Tokens', value: '196 × 768', hot: true },
      { label: 'Parameters', value: '590,592' },
      { label: 'Same op as', value: 'Conv2d, kernel = stride' },
    ],
    view: () => row(
      table({ title: 'where convolutions live in modern AI', cols: ['model', 'what the convolution does'],
        rows: [['ViT, multimodal LLMs', 'patch embedding: image → tokens'], ['ResNet, EfficientNet', 'the whole backbone'], ['YOLO detectors', 'finds and boxes objects'], ['Stable Diffusion 1, 2', 'U-Net denoiser, with attention'], ['Whisper', 'two 1D convs on the audio']],
        rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_PATCH, 'python', 'patch_embed.py'), output(OUT_PATCH, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about CNNs',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 4, 6 and 8 are the ones people most often get half right: the parameter formula (one bias per filter), how far shift invariance really goes, and why residual connections help the gradient.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Interviewers often hand you a layer stack and ask for the output shape and the parameter count. Do it out loud with the two formulas, layer by layer; that is usually what they want to hear.' },
    view: () => row(col(...CNN_QA.slice(0, 5)), col(...CNN_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper or in a notebook before you look at the output. The answers were printed by running the solutions (part 12 of the code panel); the file runs on its own.',
      'Exercises 1 to 3 are the sums interviewers ask for on a whiteboard. Exercises 4 and 5 reuse the edge filter and the gradient trick from steps 2 and 4.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Train the step 6 CNN with nn.BatchNorm2d after each conv and with 3 times the learning rate. Does it still train, and does test accuracy move? Then replace the two MaxPool2d layers with stride-2 convolutions and compare parameter counts.' },
    lines: part(12),
    view: () => row(
      col(...CNN_PRACTICE_CARDS),
      col(
        codeBox(CNN_PY_PRACTICE, 'python', 'practice.py'),
        output(CNN_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
