// 09 · Image Generation: the main families of image generators, each trained
// for real on small images. Images as numbers, autoencoders and latent space,
// VAEs, GANs and mode collapse, autoregressive pixels and image tokens,
// diffusion (09 Diffusion Models goes deeper), FID with precision and recall,
// conditioning on a label, image-to-image and inpainting, and speed and
// latent space at real sizes. 06 CNNs covers convolution; 07 and 08 cover
// the autoregressive idea for text.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// scikit-learn 1.10 on a 4-core CPU (run, not typed). The data is
// scikit-learn's 8 x 8 handwritten digits (1,797 images, bundled, no
// download), so every model trains in minutes; real models use the same ideas
// at far larger sizes. Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_PIX = String.raw`# An image is a grid of numbers. These are 8 x 8 handwritten digits (scikit-learn's digits set,
# 1,797 images, values 0-16), small enough to train every kind of image generator on a CPU.
import math, time, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.manual_seed(0); torch.set_num_threads(4)
d = load_digits(); X = torch.tensor(d.images, dtype=torch.float32).reshape(-1, 64) / 16; y = torch.tensor(d.target)
perm = torch.randperm(len(X)); tr, te = perm[:1500], perm[1500:]
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print(f'one image: {tuple(d.images[0].shape)} = {X.shape[1]} numbers; data set {tuple(X.shape)}; values {X.min():.0f} to {X.max():.0f}')
for name, (h, w, c) in (('phone photo 12 MP', (3000, 4000, 3)), ('Stable Diffusion 1.5 image', (512, 512, 3)),
                        ('SDXL image', (1024, 1024, 3)), ('SD latent for 512 x 512', (64, 64, 4))):
    print(f'{name:<26} {h} x {w} x {c} = {h * w * c:>12,} numbers')
# Two checks used in every step. Realism: distance to the nearest real training image (lower is
# better). A judge: a small classifier that says which digit an image shows.
def nearest(imgs): return torch.cdist(imgs.clamp(0, 1), Xtr).min(1).values.mean().item()
judge = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.Adam(judge.parameters(), 3e-3)
for _ in range(400):
    loss = F.cross_entropy(judge(Xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
judge.eval()
def classes(imgs):
    with torch.no_grad(): return judge(imgs.clamp(0, 1)).argmax(1)
print(f'judge accuracy on held-out digits {(classes(Xte) == yte).float().mean():.1%}')
print(f'real held-out digits: distance to nearest training image {nearest(Xte):.2f}')
# Naive generator: sample every pixel on its own, with that pixel's mean and spread.
mu, sd = Xtr.mean(0), Xtr.std(0)
indep = (mu + sd * torch.randn(500, 64)).clamp(0, 1)
print(f'pixels sampled independently: {nearest(indep):.2f}  (pixels must agree with their neighbours)')
print(f'the average of all images: {nearest(mu[None]):.2f}')`;
const OUT_PIX = String.raw`one image: (8, 8) = 64 numbers; data set (1797, 64); values 0 to 1
phone photo 12 MP          3000 x 4000 x 3 =   36,000,000 numbers
Stable Diffusion 1.5 image 512 x 512 x 3 =      786,432 numbers
SDXL image                 1024 x 1024 x 3 =    3,145,728 numbers
SD latent for 512 x 512    64 x 64 x 4 =       16,384 numbers
judge accuracy on held-out digits 97.6%
real held-out digits: distance to nearest training image 1.05
pixels sampled independently: 1.98  (pixels must agree with their neighbours)
the average of all images: 1.52`;
const PY_AE = String.raw`# An autoencoder squeezes each image into a few numbers (the latent) and rebuilds it.
def mlp(*sizes, last=None):
    layers = []
    for a, b in zip(sizes, sizes[1:]): layers += [nn.Linear(a, b), nn.ReLU()]
    layers = layers[:-1] + ([last] if last else []); return nn.Sequential(*layers)
def train(params, loss_fn, steps=3000, lr=2e-3, bs=128, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(params, lr)
    for _ in range(steps):
        xb = Xtr[torch.randint(len(Xtr), (bs,))]; loss = loss_fn(xb); opt.zero_grad(); loss.backward(); opt.step()
aes = {}
for z in (2, 8, 16):
    enc_, dec_ = mlp(64, 128, z), mlp(z, 128, 64, last=nn.Sigmoid())
    train(list(enc_.parameters()) + list(dec_.parameters()), lambda xb: F.mse_loss(dec_(enc_(xb)), xb))
    with torch.no_grad():
        rec = F.mse_loss(dec_(enc_(Xte)), Xte).item(); Z = enc_(Xtr)
        rand = dec_(Z.mean(0) + Z.std(0) * torch.randn(500, z))   # random points in the latent space
    aes[z] = (enc_, dec_)
    print(f'latent {z:>2} numbers ({64 // z:>2}x smaller): rebuild error {rec:.4f}, random latent decoded -> nearest real {nearest(rand):.2f}')`;
const OUT_AE = String.raw`latent  2 numbers (32x smaller): rebuild error 0.0340, random latent decoded -> nearest real 1.12
latent  8 numbers ( 8x smaller): rebuild error 0.0115, random latent decoded -> nearest real 1.48
latent 16 numbers ( 4x smaller): rebuild error 0.0061, random latent decoded -> nearest real 1.69`;
const PY_VAE = String.raw`# A VAE makes the latent space usable for sampling: the encoder outputs a mean and a spread,
# and a KL term pulls every image's code toward a standard normal N(0, 1).
class VAE(nn.Module):
    def __init__(self, z=8):
        super().__init__(); self.e, self.d, self.z = mlp(64, 128, 2 * z), mlp(z, 128, 64, last=nn.Sigmoid()), z
    def loss(self, xb, beta=1.0):
        m, logv = self.e(xb).chunk(2, 1); zz = m + torch.randn_like(m) * (0.5 * logv).exp()   # reparameterisation trick
        rec = F.binary_cross_entropy(self.d(zz), xb, reduction='sum') / len(xb)
        kl = 0.5 * (m ** 2 + logv.exp() - 1 - logv).sum() / len(xb)
        return rec + beta * kl
    def sample(self, n):
        with torch.no_grad(): return self.d(torch.randn(n, self.z))
for beta in (0.1, 1.0, 4.0):
    v = VAE(); train(v.parameters(), lambda xb: v.loss(xb, beta))
    with torch.no_grad(): m, _ = v.e(Xte).chunk(2, 1); rec = F.mse_loss(v.d(m), Xte).item()
    print(f'VAE beta {beta:<4}: rebuild error {rec:.4f}, samples from N(0, 1) -> nearest real {nearest(v.sample(500)):.2f}')
    if beta == 1.0: vae = v
# Walk in a straight line between a 0 and a 1 in latent space and ask the judge what it sees.
a, b = Xte[yte == 0][0], Xte[yte == 1][0]
with torch.no_grad():
    za, zb = vae.e(a[None]).chunk(2, 1)[0], vae.e(b[None]).chunk(2, 1)[0]
    path = vae.d(torch.cat([za + (zb - za) * t for t in torch.linspace(0, 1, 7)]))
print('0 -> 1 in 7 steps, judge reads:', classes(path).tolist())`;
const OUT_VAE = String.raw`VAE beta 0.1 : rebuild error 0.0113, samples from N(0, 1) -> nearest real 1.37
VAE beta 1.0 : rebuild error 0.0238, samples from N(0, 1) -> nearest real 1.14
VAE beta 4.0 : rebuild error 0.0743, samples from N(0, 1) -> nearest real 1.50
0 -> 1 in 7 steps, judge reads: [0, 0, 6, 6, 8, 1, 1]`;
const PY_GAN = String.raw`# A GAN trains two networks against each other: the generator turns noise into images, the
# discriminator tries to tell them from real ones. No rebuild loss, no explicit probability.
def train_gan(steps=4000, seed=0, noise=0.0):
    torch.manual_seed(seed); act = lambda: nn.LeakyReLU(0.2)
    G = nn.Sequential(nn.Linear(16, 128), act(), nn.Linear(128, 128), act(), nn.Linear(128, 64), nn.Sigmoid())
    D = nn.Sequential(nn.Linear(64, 128), act(), nn.Linear(128, 64), act(), nn.Linear(64, 1))
    og, od = (torch.optim.Adam(m.parameters(), 2e-4, betas=(0.5, 0.999)) for m in (G, D))
    blur = lambda t: t + noise * torch.randn_like(t)                # "instance noise": blur what D sees
    for _ in range(steps):
        real = Xtr[torch.randint(len(Xtr), (128,))]; fake = G(torch.randn(128, 16))
        ld = (F.binary_cross_entropy_with_logits(D(blur(real)), torch.ones(128, 1))
              + F.binary_cross_entropy_with_logits(D(blur(fake.detach())), torch.zeros(128, 1)))
        od.zero_grad(); ld.backward(); od.step()
        lg = F.binary_cross_entropy_with_logits(D(blur(fake)), torch.ones(128, 1))   # G wants D to say "real"
        og.zero_grad(); lg.backward(); og.step()
    return G
def coverage(imgs): return torch.bincount(classes(imgs), minlength=10).tolist()   # digits the judge sees
for label, kw in (('plain, 4,000 steps', {}), ('instance noise 0.1, 12,000 steps', dict(noise=0.1, steps=12000))):
    for seed in (0, 1, 2):
        G = train_gan(seed=seed, **kw)
        with torch.no_grad(): s = G(torch.randn(500, 16))
        c = coverage(s)
        print(f'GAN {label}, seed {seed}: nearest real {nearest(s):.2f}, digits missing {c.count(0)}, most common {max(c)} of 500')
        if label.startswith('instance') and seed == 1: gan = G
c = coverage(vae.sample(500)); print(f'VAE samples for comparison: digits missing {c.count(0)}, most common {max(c)} of 500')`;
const OUT_GAN = String.raw`GAN plain, 4,000 steps, seed 0: nearest real 2.19, digits missing 6, most common 199 of 500
GAN plain, 4,000 steps, seed 1: nearest real 2.06, digits missing 1, most common 97 of 500
GAN plain, 4,000 steps, seed 2: nearest real 2.23, digits missing 4, most common 212 of 500
GAN instance noise 0.1, 12,000 steps, seed 0: nearest real 1.65, digits missing 0, most common 83 of 500
GAN instance noise 0.1, 12,000 steps, seed 1: nearest real 1.43, digits missing 0, most common 73 of 500
GAN instance noise 0.1, 12,000 steps, seed 2: nearest real 1.46, digits missing 0, most common 89 of 500
VAE samples for comparison: digits missing 0, most common 70 of 500`;
const PY_AR = String.raw`# Autoregressive images: treat the 64 pixels as a sequence of tokens (17 grey levels) and
# predict each pixel from the ones before it, like an LLM predicts words. Reading order: row by row.
Ttr, Tte = (torch.tensor(d.images, dtype=torch.long).reshape(-1, 64)[i] for i in (tr, te))   # integers 0..16
class PixelGPT(nn.Module):
    def __init__(self, V=18, D=64, L=3):
        super().__init__(); self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(64, D)
        layer = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.2, batch_first=True, norm_first=True)
        self.body, self.head = nn.TransformerEncoder(layer, L, enable_nested_tensor=False), nn.Linear(D, 17)
        self.register_buffer('mask', nn.Transformer.generate_square_subsequent_mask(64))
    def forward(self, t):                                  # t: (B, 64); input is [START] + first 63 pixels
        inp = torch.cat([torch.full((len(t), 1), 17), t[:, :-1]], 1)
        return self.head(self.body(self.tok(inp) + self.pos(torch.arange(64)), mask=self.mask, is_causal=True))
torch.manual_seed(0); pg = PixelGPT(); opt = torch.optim.Adam(pg.parameters(), 2e-3)
for step in range(800):                                # stopped early: it memorises the 1,500 images fast
    tb = Ttr[torch.randint(len(Ttr), (128,))]; loss = F.cross_entropy(pg(tb).flatten(0, 1), tb.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
pg.eval()
with torch.no_grad(): nll = F.cross_entropy(pg(Tte).flatten(0, 1), Tte.flatten()).item()
print(f'held-out: {nll / math.log(2):.2f} bits per pixel (exact likelihood; uniform guessing = {math.log2(17):.2f})')
def sample_ar(n, seed=0):
    g = torch.Generator().manual_seed(seed); t = torch.zeros(n, 64, dtype=torch.long)
    with torch.no_grad():
        for i in range(64):                                # one network pass per pixel
            p = F.softmax(pg(t)[:, i], -1); t[:, i] = torch.multinomial(p, 1, generator=g)[:, 0]
    return t.float() / 16
t0 = time.perf_counter(); ar = sample_ar(500); t_ar = time.perf_counter() - t0
c = coverage(ar)
print(f'500 samples: nearest real {nearest(ar):.2f}, digits missing {c.count(0)}, most common {max(c)}; 64 passes, {t_ar:.2f} s')
print('a 512 x 512 RGB image pixel by pixel = 786,432 passes; image tokens from a VQ autoencoder (32 x 32) = 1,024')`;
const OUT_AR = String.raw`held-out: 1.87 bits per pixel (exact likelihood; uniform guessing = 4.09)
500 samples: nearest real 1.44, digits missing 0, most common 80; 64 passes, 5.67 s
a 512 x 512 RGB image pixel by pixel = 786,432 passes; image tokens from a VQ autoencoder (32 x 32) = 1,024`;
const PY_DIF = String.raw`# Diffusion (the next lesson goes deep): add noise to real images step by step, train a network
# to predict that noise, then generate by starting from pure noise and removing it step by step.
T = 100; betas = torch.linspace(1e-4, 0.1, T); abar = torch.cumprod(1 - betas, 0)
class Denoiser(nn.Module):                                  # sees a noisy image, the step t and a label
    def __init__(self):
        super().__init__(); self.lab = nn.Embedding(11, 32)  # label 10 = "no label"
        self.net = nn.Sequential(nn.Linear(64 + 32 + 32, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 64))
    def forward(self, x, t, lab):
        f = torch.exp(-math.log(1000) * torch.arange(16) / 16) * t[:, None]   # sine features of the step
        return self.net(torch.cat([x, torch.sin(f), torch.cos(f), self.lab(lab)], 1))
torch.manual_seed(0); den = Denoiser(); opt = torch.optim.Adam(den.parameters(), 1e-3)
for step in range(20000):
    i = torch.randint(len(Xtr), (128,)); x0 = Xtr[i] * 2 - 1                # pixels in [-1, 1]
    t = torch.randint(T, (128,)); eps = torch.randn_like(x0)
    xt = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps        # jump straight to step t
    lab = torch.where(torch.rand(128) < 0.1, 10, ytr[i])                     # 10% of the time, no label
    loss = F.mse_loss(den(xt, t.float(), lab), eps); opt.zero_grad(); loss.backward(); opt.step()
def sample_diff(n, lab=None, seed=0, start=None, t_start=T - 1, keep=None):
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, 64, generator=g) if start is None else start
    lab = torch.full((n,), 10) if lab is None else lab
    with torch.no_grad():
        for t in range(t_start, -1, -1):
            eps = den(x, torch.full((n,), float(t)), lab)
            x0 = ((x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()).clamp(-1, 1)   # the model's guess of the clean image
            if t == 0: x = x0 if keep is None else keep[0] * keep[1] + (1 - keep[0]) * x0; break
            ab1 = abar[t - 1]                                                    # step back to t - 1 (DDPM posterior)
            x = (ab1.sqrt() * betas[t] * x0 + (1 - betas[t]).sqrt() * (1 - ab1) * x) / (1 - abar[t])
            x = x + ((1 - ab1) / (1 - abar[t]) * betas[t]).sqrt() * torch.randn(n, 64, generator=g)
            if keep is not None:                                   # inpainting: put back known pixels
                m, xr = keep; xk = ab1.sqrt() * xr + (1 - ab1).sqrt() * torch.randn(n, 64, generator=g)
                x = m * xk + (1 - m) * x
    return ((x + 1) / 2).clamp(0, 1)
t0 = time.perf_counter(); dif = sample_diff(500); t_dif = time.perf_counter() - t0
c = coverage(dif)
print(f'500 samples: nearest real {nearest(dif):.2f}, digits missing {c.count(0)}, most common {max(c)}; {T} passes, {t_dif:.2f} s')
print(f'noise left at the last step: {(1 - abar[-1]).sqrt():.3f} of the signal is noise, {abar[-1].sqrt():.3f} is image')`;
const OUT_DIF = String.raw`500 samples: nearest real 1.33, digits missing 0, most common 85; 100 passes, 0.27 s
noise left at the last step: 0.997 of the signal is noise, 0.075 is image`;
const PY_FID = String.raw`# Measuring image generators. FID: describe each image by features from a trained network,
# fit a Gaussian (mean, covariance) to real and to generated features, and measure the gap.
# Real FID uses Inception-v3 features on 50,000 images; here the judge's 32 features, 297 images.
import numpy as np, scipy.linalg
def feats(imgs):
    with torch.no_grad(): return judge[:4](imgs.clamp(0, 1)).double().numpy()
ref = feats(Xtr)
def fid(imgs):
    a = feats(imgs); m1, m2 = a.mean(0), ref.mean(0); c1, c2 = (np.cov(z, rowvar=False) + 1e-6 * np.eye(32) for z in (a, ref))   # tiny ridge keeps sqrtm stable
    root = scipy.linalg.sqrtm(c1 @ c2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * root))
def prec_recall(imgs, k=3):                    # precision: looks real; recall: covers the real variety
    a, b = torch.tensor(feats(imgs)), torch.tensor(ref[:297])
    rb = torch.cdist(b, b).kthvalue(k + 1, 1).values; ra = torch.cdist(a, a).kthvalue(k + 1, 1).values
    dab = torch.cdist(a, b)
    return (dab <= rb[None]).any(1).float().mean().item(), (dab.T <= ra[None]).any(1).float().mean().item()
with torch.no_grad(): gan_s = gan(torch.randn(500, 16))
sets = {'real held-out digits': Xte, 'pixels sampled independently': indep, 'VAE': vae.sample(500), 'GAN': gan_s,
        'autoregressive': ar, 'diffusion': dif}
print('297 images each     FID (lower = better)   precision   recall')
for k, v in sets.items():
    p, r = prec_recall(v[:297])
    print(f'{k:<29} {fid(v[:297]):>8.1f} {p:>13.0%} {r:>8.0%}')`;
const OUT_FID = String.raw`297 images each     FID (lower = better)   precision   recall
real held-out digits               1.5           91%      91%
pixels sampled independently      56.5           87%      27%
VAE                               15.0           92%      48%
GAN                               14.5           70%      63%
autoregressive                     5.5           70%      94%
diffusion                         15.8           77%      77%`;
const PY_COND = String.raw`# Conditioning: give the generator what you want. The same denoiser was trained with the digit
# label (and with no label 10% of the time). Text-to-image models use a text encoder instead.
want = torch.arange(10).repeat_interleave(50)
cond = sample_diff(500, lab=want, seed=1)
hit = (classes(cond) == want).float()
print(f'asked for each digit 50 times: the judge agrees {hit.mean():.0%}; worst digit '
      f'{int(hit.view(10, 50).mean(1).argmin())} at {hit.view(10, 50).mean(1).min():.0%}')
print(f'no label: the judge agrees with a random digit {(classes(dif[:500]) == want).float().mean():.0%} (chance 10%)')
print(f'nearest real: with labels {nearest(cond):.2f}, without {nearest(dif):.2f}')`;
const OUT_COND = String.raw`asked for each digit 50 times: the judge agrees 98%; worst digit 1 at 90%
no label: the judge agrees with a random digit 9% (chance 10%)
nearest real: with labels 1.03, without 1.33`;
const PY_EDIT = String.raw`# Editing a real image with the same denoiser. Image-to-image: add some noise ("strength"),
# then denoise, optionally toward a new label. Inpainting: regenerate only the masked pixels.
src = Xte[:200] * 2 - 1; orig = classes(Xte[:200])
g = torch.Generator().manual_seed(7)
for strength in (0.2, 0.5, 0.8):
    ts = int(strength * (T - 1)); noisy = abar[ts].sqrt() * src + (1 - abar[ts]).sqrt() * torch.randn(src.shape, generator=g)
    out = sample_diff(200, start=noisy, t_start=ts, seed=2)
    to8 = sample_diff(200, lab=torch.full((200,), 8), start=noisy, t_start=ts, seed=2)
    print(f'strength {strength}: same digit kept {(classes(out) == orig).float().mean():.0%}, pixels changed '
          f'{(out - Xte[:200]).abs().mean():.3f}; asked to become an 8: {(classes(to8) == 8).float().mean():.0%}')
hole = torch.zeros(8, 8); hole[2:6, 2:6] = 1; m = 1 - hole.flatten()   # keep the edge, regenerate the 4 x 4 centre
inp = sample_diff(200, keep=(m, src), seed=3)
naive = Xte[:200] * m + Xtr.mean(0) * (1 - m)                   # fill the hole from the average image
for name, v in (('diffusion inpainting', inp), ('average fill', naive)):
    err = ((v - Xte[:200]).abs() * (1 - m)).sum(1).mean() / 16
    print(f'{name:<20}: digit kept {(classes(v) == orig).float().mean():.0%}, error in the hole {err:.3f}, nearest real {nearest(v):.2f}')`;
const OUT_EDIT = String.raw`strength 0.2: same digit kept 81%, pixels changed 0.093; asked to become an 8: 69%
strength 0.5: same digit kept 25%, pixels changed 0.181; asked to become an 8: 99%
strength 0.8: same digit kept 12%, pixels changed 0.226; asked to become an 8: 99%
diffusion inpainting: digit kept 70%, error in the hole 0.288, nearest real 1.38
average fill        : digit kept 65%, error in the hole 0.342, nearest real 1.60`;
const PY_SPEED = String.raw`# Speed: a VAE or GAN makes an image in one network pass; autoregressive needs a pass per
# token; diffusion a pass per step. Times for 500 digits on this CPU:
def timed(f):
    t0 = time.perf_counter(); f(); return time.perf_counter() - t0
with torch.no_grad():
    rows = [('VAE', 1, timed(lambda: vae.sample(500))), ('GAN', 1, timed(lambda: gan(torch.randn(500, 16)))),
            ('autoregressive', 64, t_ar), ('diffusion', T, t_dif)]
for k, passes, s in rows: print(f'{k:<15} {passes:>4} passes   {s * 1000:8.1f} ms')
# Why big models diffuse in a latent space: the same work on far fewer numbers.
pix, lat = 512 * 512 * 3, 64 * 64 * 4
print(f'512 x 512 image: {pix:,} pixel values vs {lat:,} latent values ({pix // lat}x fewer); '
      f'50 steps -> 4 steps with a distilled model: {50 // 4}x fewer passes')`;
const OUT_SPEED = String.raw`VAE                1 passes        0.3 ms
GAN                1 passes        0.3 ms
autoregressive    64 passes     5667.1 ms
diffusion        100 passes      271.0 ms
512 x 512 image: 786,432 pixel values vs 16,384 latent values (48x fewer); 50 steps -> 4 steps with a distilled model: 12x fewer passes`;
const IMG_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. a 768 x 768 RGB image, and an autoencoder that shrinks each side 8x and keeps 4 channels
pix = 768 * 768 * 3; lat = (768 // 8) * (768 // 8) * 4
print(f'P1 pixels {pix:,}, latent {768 // 8} x {768 // 8} x 4 = {lat:,}, {pix / lat:.0f}x fewer numbers')

# P2. KL from N(m, v) to N(0, 1) for one latent number: 0.5 * (m^2 + v - 1 - ln v)
ln = lambda x: sum(2 * ((x - 1) / (x + 1)) ** (2 * k + 1) / (2 * k + 1) for k in range(60))   # ln without imports
for m, v in ((0.0, 1.0), (1.0, 0.25)):
    print(f'P2 mean {m}, variance {v}: KL = {0.5 * (m * m + v - 1 - ln(v)):.3f}')

# P3. forward diffusion in one jump: x_t = sqrt(abar) * x0 + sqrt(1 - abar) * noise
abar, x0, noise = 0.25, 0.8, -1.0
print(f'P3 x_t = {abar ** 0.5:.2f} * {x0} + {(1 - abar) ** 0.5:.3f} * ({noise}) = {abar ** 0.5 * x0 + (1 - abar) ** 0.5 * noise:.3f}')

# P4. network passes for one 256 x 256 grey image, at 20 ms (autoregressive) or 50 ms (diffusion) per pass
for name, passes, ms in (('pixel by pixel', 256 * 256, 20), ('16 x 16 image tokens', 16 * 16, 20), ('diffusion, 30 steps', 30, 50)):
    print(f'P4 {name:<20} {passes:>6,} passes = {passes * ms / 1000:,.1f} s')

# P5. FID with one feature: real mean 0, variance 1; generated mean 0.5, variance 0.25
m1, v1, m2, v2 = 0.0, 1.0, 0.5, 0.25
print(f'P5 FID = (m1 - m2)^2 + v1 + v2 - 2 * sqrt(v1 * v2) = {(m1 - m2) ** 2 + v1 + v2 - 2 * (v1 * v2) ** 0.5:.2f}')`;
const IMG_OUT_PRACTICE = String.raw`P1 pixels 1,769,472, latent 96 x 96 x 4 = 36,864, 48x fewer numbers
P2 mean 0.0, variance 1.0: KL = 0.000
P2 mean 1.0, variance 0.25: KL = 0.818
P3 x_t = 0.50 * 0.8 + 0.866 * (-1.0) = -0.466
P4 pixel by pixel       65,536 passes = 1,310.7 s
P4 16 x 16 image tokens    256 passes = 5.1 s
P4 diffusion, 30 steps      30 passes = 1.5 s
P5 FID = (m1 - m2)^2 + v1 + v2 - 2 * sqrt(v1 * v2) = 0.50`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['images as numbers', PY_PIX],
  ['autoencoders', PY_AE],
  ['VAEs', PY_VAE],
  ['GANs and mode collapse', PY_GAN],
  ['autoregressive pixels', PY_AR],
  ['diffusion preview', PY_DIF],
  ['FID, precision and recall', PY_FID],
  ['conditioning', PY_COND],
  ['image-to-image and inpainting', PY_EDIT],
  ['speed and latent space', PY_SPEED],
  ['practice: solutions', IMG_PY_PRACTICE],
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

const IMG_QA = [
  card('1. Why is generating an image hard?', 'An image is a large array of numbers (786,432 for one 512 × 512 RGB image) whose values depend on each other. Sampling each pixel on its own, even with the right mean and spread per pixel, gave noise: 1.98 from the nearest real digit vs 1.05 for real held-out digits (step 1). A generator must model how pixels go together.'),
  card('2. What is an autoencoder, and why can it not generate on its own?', 'An encoder squeezes an image into a few latent numbers and a decoder rebuilds it. A bigger latent rebuilds better (error 0.0340 → 0.0061 from 2 to 16 numbers) but random latent points decode to junk more often (1.12 → 1.69 from the nearest real image), because the codes fill only part of the space, with holes between them (step 2).'),
  card('3. How does a VAE differ from an autoencoder?', 'The encoder outputs a mean and a spread, the code is sampled with the reparameterisation trick, and a KL term pulls all codes toward N(0, 1). Then samples from N(0, 1) decode to digits: 1.14 from the nearest real image, close to real digits’ 1.05 (step 3). β trades sharp rebuilds against a well-filled latent space; VAE samples tend to be blurry.'),
  card('4. How does a GAN train, and what is mode collapse?', 'A generator makes images from noise and a discriminator learns to tell them from real ones; each trains against the other. Training is unstable: plain runs collapsed onto a few digits, with up to 6 of 10 digits missing and one digit making 212 of 500 samples. Instance noise and longer training covered all 10 digits (step 4). GANs are fast (one pass) and sharp but hard to train.'),
  card('5. How do autoregressive image models work?', 'They treat pixels or image tokens as a sequence and predict each from the ones before, exactly like an LLM. They give an exact likelihood (1.87 bits per pixel on held-out digits vs 4.09 for guessing) but need one pass per token: 64 passes took 5.7 s for 500 digits vs 0.3 ms for the VAE (steps 5 and 10). At real sizes they work on tokens from a VQ autoencoder, not raw pixels.'),
  card('6. What is diffusion, in one minute?', 'Training: add Gaussian noise to real images at a random level and teach a network to predict that noise. Generating: start from pure noise and remove a little at each of many steps. Here 100 steps gave samples 1.33 from the nearest real image, with all 10 digits present (step 6). Its strengths are stable training, good variety and easy conditioning and editing.'),
  card('7. What is FID, and what does it miss?', 'Embed real and generated images with a trained network, fit a Gaussian to each set, and compute the Fréchet distance between them; lower is better (real held-out 1.5, independent pixels 56.5 here). One number mixes quality and variety, so also report precision (looks real) and recall (covers real variety): the VAE had 92% precision but 48% recall (step 7). FID needs many images and says nothing about prompt match.'),
  card('8. How does a model follow a prompt?', 'It is trained with the condition as an extra input: here the digit label, in text-to-image models text embeddings from a text encoder (CLIP or T5) fed in through cross-attention. Asked for each digit 50 times, the judge agreed 98% vs 9% without the label (step 8). For text-to-image, measure prompt match with a CLIP score or a VQA-style check.'),
  card('9. How do image-to-image and inpainting work with diffusion?', 'Image-to-image noises a real image part way (the strength) and denoises it, optionally toward a new prompt: strength 0.2 kept the digit 81% of the time, 0.5 kept it 25%, and turning digits into an 8 worked 99% from 0.5 (step 9). Inpainting regenerates only masked pixels and puts back the known ones at every step: error in the hole 0.288 vs 0.342 for an average fill.'),
  card('10. Why do Stable Diffusion-style models work in a latent space?', 'Each step is a full network pass, so cost grows with the numbers per step. An autoencoder shrinks a 512 × 512 image from 786,432 values to a 64 × 64 × 4 latent of 16,384 (48× fewer); diffusion runs there and the decoder makes pixels at the end (step 10). Distilled models cut 50 steps to 1–4 for real-time generation.'),
];

const IMG_PRACTICE_CARDS = [
  card('P1. Latent size', 'A 768 × 768 RGB image and an autoencoder that shrinks each side 8× and keeps 4 channels. How many numbers before and after, and how many times fewer?'),
  card('P2. KL by hand', 'KL from N(m, v) to N(0, 1) for one latent number is 0.5 × (m² + v − 1 − ln v). Compute it for (m 0, v 1) and (m 1, v 0.25).'),
  card('P3. One noising jump', 'x_t = √ᾱ × x₀ + √(1 − ᾱ) × noise. With ᾱ = 0.25, x₀ = 0.8 and noise = −1, what is x_t?'),
  card('P4. Passes and time', 'One 256 × 256 grey image: pixel by pixel at 20 ms per pass, 16 × 16 image tokens at 20 ms, or 30 diffusion steps at 50 ms. How many passes and seconds each?'),
  card('P5. FID with one feature', 'FID = (m₁ − m₂)² + v₁ + v₂ − 2√(v₁v₂) in one dimension. Real: mean 0, variance 1. Generated: mean 0.5, variance 0.25. FID?'),
  card('Say it out loud', 'In one minute: “Compare VAEs, GANs, autoregressive models and diffusion for image generation, and say how you would evaluate a text-to-image model.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-image-generation',
  code,
  factsTitle: 'Image generation',
  factsFoot: 'VAEs are fast but blurry, GANs are fast and sharp but unstable, autoregressive models give exact likelihoods but need a pass per token, and diffusion trades many passes for stable training, variety and easy conditioning and editing. Judge generators by quality, variety and prompt match together.',
  steps: [
  {
    label: 'Images',
    title: 'An image is a grid of numbers that depend on each other',
    kind: 'Concept',
    body: [
      'A grey image is a height × width grid of numbers; a colour image has 3 channels (red, green, blue). These digits are 8 × 8 = <strong>64 numbers</strong>, scaled to 0–1. One 512 × 512 colour image is <strong>786,432</strong> numbers, and a 12-megapixel photo 36 million.',
      'An <strong>image generator</strong> learns the distribution of real images and draws new samples from it. The hard part is that pixels are not independent: neighbours must agree to form strokes and shapes.',
      'Check that with a naive generator: sample every pixel on its own, using that pixel’s mean and spread over the data. The result is 1.98 away from the nearest real training digit, against <strong>1.05</strong> for real held-out digits. Every model below is measured the same way, plus a small classifier (the <strong>judge</strong>, 97.6% accurate) that says which digit an image shows.',
    ],
    example: { title: 'Four families, this lesson', steps: [
      'VAE: encode to a latent, decode samples from N(0, 1).',
      'GAN: a generator trained against a discriminator.',
      'Autoregressive: one pixel or token at a time.',
      'Diffusion: remove noise step by step.',
    ] },
    note: { title: 'In AI', text: 'PyTorch stores images as (channels, height, width); NumPy, PIL and most image files use (height, width, channels). Mixing them up is a classic bug (06 CNNs).' },
    plain: [
      { term: 'pixel', means: 'One cell of the image grid, with one value per channel.', everyday: 'One tile in a mosaic.', ai: 'A number in the image tensor.' },
      { term: 'distribution of images', means: 'Which images are likely and which are not.', everyday: 'Knowing what a handwritten 7 can look like.', ai: 'What a generator learns.' },
    ],
    lines: part(1),
    facts: [
      { label: 'One digit', value: '64 numbers' },
      { label: '512 × 512 RGB', value: '786,432 numbers' },
      { label: 'Real digits, nearest', value: '1.05', hot: true },
      { label: 'Independent pixels', value: '1.98' },
    ],
    view: () => row(
      table({ title: 'distance to the nearest real training digit', cols: ['distance'],
        rows: [['1.05'], ['1.98'], ['1.52']], lead: (i) => ['real held-out digits', 'pixels sampled independently', 'the average image'][i], rowTone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_PIX, 'python', 'images_as_numbers.py'), output(OUT_PIX, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Autoencoder',
    title: 'Autoencoders: squeeze into a latent, rebuild',
    kind: 'Step',
    body: [
      'An <strong>autoencoder</strong> has an <strong>encoder</strong> that turns an image into a few numbers, the <strong>latent</strong> code, and a <strong>decoder</strong> that rebuilds the image from it. It trains only on rebuild error, with no labels.',
      'From 2 to 16 latent numbers, rebuild error fell from 0.0340 to <strong>0.0061</strong>. But decoding random latent points got <strong>worse</strong>: 1.12 → 1.69 from the nearest real digit. The codes of real images fill only parts of the latent space; a random point often lands in a hole the decoder never learned.',
      'So an autoencoder is a compressor, not yet a generator. It is still central to image generation: Stable Diffusion and similar models run in an autoencoder’s latent space (step 10).',
    ],
    example: { title: 'What autoencoders are used for', steps: [
      'Compression into a small latent.',
      'Denoising and anomaly detection (high rebuild error).',
      'The latent space of latent diffusion.',
      'Image tokens for autoregressive models (VQ).',
    ] },
    note: { title: 'Interview tip', text: 'The one-line answer to “why not sample from an autoencoder?”: nothing forces the latent space to be filled smoothly, so random codes fall between the real ones.' },
    plain: [
      { term: 'latent', means: 'The small set of numbers the encoder makes.', everyday: 'A short summary of a long story.', ai: 'z, the code.' },
      { term: 'decoder', means: 'The network that turns a latent back into an image.', everyday: 'Rebuilding a dish from its recipe.', ai: 'Generator half.' },
    ],
    lines: part(2),
    facts: [
      { label: '2 numbers', value: 'error 0.0340, random 1.12' },
      { label: '8 numbers', value: 'error 0.0115, random 1.48' },
      { label: '16 numbers', value: 'error 0.0061, random 1.69', hot: true },
      { label: 'Real digits', value: '1.05' },
    ],
    view: () => row(
      table({ title: 'latent size vs rebuild and random samples', cols: ['rebuild error', 'random → nearest real'],
        rows: [['0.0340', '1.12'], ['0.0115', '1.48'], ['0.0061', '1.69']], lead: (i) => ['2 numbers', '8 numbers', '16 numbers'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_AE, 'python', 'autoencoder.py'), output(OUT_AE, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'VAE',
    title: 'VAEs: a latent space you can sample from',
    kind: 'Step',
    body: [
      'A <strong>variational autoencoder</strong> (VAE) makes the encoder output a <strong>mean and a spread</strong> for each latent number. The code is sampled from them (the <strong>reparameterisation trick</strong> keeps it trainable), and a <strong>KL term</strong> pulls every code toward a standard normal N(0, 1). Then N(0, 1) itself is a good place to sample from.',
      'With 8 latent numbers and β = 1 (the weight on the KL term), samples from N(0, 1) were <strong>1.14</strong> from the nearest real digit, close to real digits’ 1.05 and far better than the plain autoencoder’s 1.48. β = 0.1 rebuilt better (0.0113) but sampled worse (1.37); β = 4 blurred everything (0.0743).',
      'The latent space is smooth: walking in a straight line from a 0 to a 1 passes through shapes the judge reads as 0, 0, 6, 6, 8, 1, 1. VAE samples are blurry, because the rebuild loss averages over many possible images.',
    ],
    example: { title: 'The VAE loss', steps: [
      'Rebuild: how well the decoded image matches.',
      'KL: how far each code’s mean and spread are from N(0, 1).',
      'Loss = rebuild + β × KL.',
      'Generate: z ~ N(0, 1), image = decoder(z).',
    ] },
    note: { title: 'In AI', text: 'The “VAE” file shipped with Stable Diffusion is this kind of model at large scale: it maps 512 × 512 × 3 images to 64 × 64 × 4 latents and back, with a small KL weight so the latents stay well-behaved.' },
    plain: [
      { term: 'KL divergence', means: 'A measure of how different two probability distributions are.', everyday: 'How far your guesses drift from the usual pattern.', ai: 'Regulariser in a VAE.' },
      { term: 'reparameterisation trick', means: 'Writing a sample as mean + spread × noise so gradients flow.', everyday: 'Rolling the dice outside the recipe.', ai: 'z = μ + σ · ε' },
    ],
    lines: part(3),
    facts: [
      { label: 'β 0.1', value: 'rebuild 0.0113, samples 1.37' },
      { label: 'β 1', value: 'rebuild 0.0238, samples 1.14', hot: true },
      { label: 'β 4', value: 'rebuild 0.0743, samples 1.50' },
      { label: '0 → 1 walk', value: '0, 0, 6, 6, 8, 1, 1' },
    ],
    view: () => row(
      table({ title: 'VAE, 8 latent numbers', cols: ['rebuild error', 'samples → nearest real'],
        rows: [['0.0113', '1.37'], ['0.0238', '1.14'], ['0.0743', '1.50']], lead: (i) => ['β 0.1', 'β 1.0', 'β 4.0'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_VAE, 'python', 'vae.py'), output(OUT_VAE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'GAN',
    title: 'GANs: a generator against a discriminator',
    kind: 'Step',
    body: [
      'A <strong>GAN</strong> (generative adversarial network) trains two networks together. The <strong>generator</strong> turns random noise into an image; the <strong>discriminator</strong> learns to tell real images from generated ones. The generator is trained to fool it. There is no rebuild loss, so GAN samples can be sharp.',
      'Training is unstable. Three plain runs (same code, different seeds) suffered <strong>mode collapse</strong>: the generator found a few outputs that fooled the discriminator and repeated them, with up to <strong>6 of 10 digits missing</strong> and one digit making 212 of 500 samples.',
      'Two common fixes, <strong>instance noise</strong> (blurring what the discriminator sees) and longer training, gave all 10 digits in all three runs, 1.43–1.65 from the nearest real digit. Large GANs (StyleGAN) make excellent faces, but diffusion replaced them for general text-to-image.',
    ],
    example: { title: 'Signs of trouble in GAN training', steps: [
      'Samples all look alike: mode collapse.',
      'Discriminator loss near 0: generator gets no signal.',
      'Losses oscillate and never settle.',
      'Results change a lot between seeds.',
    ] },
    note: { title: 'Interview tip', text: 'Explain mode collapse with a count, not a picture: “ask a classifier what the samples show; if a few classes take most samples and some never appear, the GAN has collapsed.”' },
    plain: [
      { term: 'discriminator', means: 'A classifier that says real or generated.', everyday: 'An art expert spotting forgeries.', ai: 'D in a GAN.' },
      { term: 'mode collapse', means: 'A generator making only a few kinds of output.', everyday: 'A cook who only ever makes one dish.', ai: 'GAN failure mode.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Plain, worst seed', value: '6 of 10 digits missing' },
      { label: 'Plain, most common', value: '212 of 500' },
      { label: 'With instance noise', value: '0 missing, all 3 seeds', hot: true },
      { label: 'Speed', value: 'one pass per image' },
    ],
    view: () => row(
      table({ title: '500 samples per run', cols: ['nearest real', 'digits missing', 'most common'],
        rows: [['2.19', '6', '199'], ['2.06', '1', '97'], ['2.23', '4', '212'], ['1.65', '0', '83'], ['1.43', '0', '73'], ['1.46', '0', '89']], lead: (i) => ['plain, seed 0', 'plain, seed 1', 'plain, seed 2', 'noise 0.1, seed 0', 'noise 0.1, seed 1', 'noise 0.1, seed 2'][i], rowTone: (i) => (i < 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_GAN, 'python', 'gan.py'), output(OUT_GAN, { title: 'Output', tone: (i) => (i < 3 ? 'drop' : i < 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Autoregressive',
    title: 'Autoregressive images: one pixel or token at a time',
    kind: 'Step',
    body: [
      'Read the 64 pixels row by row as a sequence of tokens (17 grey levels), and train a small causal Transformer to predict each pixel from the ones before it, exactly like an LLM predicts words (08 LLM Fundamentals).',
      'Autoregressive models give an <strong>exact likelihood</strong>: <strong>1.87 bits per pixel</strong> on held-out digits, against 4.09 for guessing. Its samples covered all 10 digits, 1.44 from the nearest real digit. It memorised the 1,500 images fast, so training stopped early (800 steps).',
      'The price is speed: one network pass per token, so 64 passes for an 8 × 8 digit and 786,432 for a 512 × 512 colour image pixel by pixel. That is why such models generate <strong>image tokens</strong> from a VQ autoencoder (for example 32 × 32 = 1,024 tokens) instead of pixels.',
    ],
    example: { title: 'Image tokens', steps: [
      'Train a VQ autoencoder: each latent cell picks one of N codebook vectors.',
      'An image becomes a grid of token ids.',
      'Train a Transformer on those token sequences.',
      'Decode generated tokens back to pixels.',
    ] },
    note: { title: 'In AI', text: 'Image tokens let one Transformer read and write both text and images, which is one route to multimodal models (09 Multimodal AI). Some recent image generators work this way, while most text-to-image systems use diffusion.' },
    plain: [
      { term: 'autoregressive', means: 'Generating each part conditioned on the parts before it.', everyday: 'Writing a sentence word by word.', ai: 'PixelCNN, image-token Transformers.' },
      { term: 'bits per pixel', means: 'Average information per pixel under the model; lower is better.', everyday: 'How many yes/no questions to guess each pixel.', ai: 'Likelihood metric.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Held-out', value: '1.87 bits per pixel', hot: true },
      { label: 'Guessing', value: '4.09 bits per pixel' },
      { label: 'Passes for 8 × 8', value: '64' },
      { label: 'Passes for 512² RGB', value: '786,432' },
    ],
    view: () => row(
      table({ title: 'pixel-by-pixel Transformer', cols: ['value'],
        rows: [['1.87 bits / pixel'], ['4.09 bits / pixel'], ['1.44'], ['0']], lead: (i) => ['held-out likelihood', 'uniform guessing', 'nearest real', 'digits missing'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_AR, 'python', 'pixel_gpt.py'), output(OUT_AR, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Diffusion',
    title: 'Diffusion: learn to remove noise',
    kind: 'Concept',
    body: [
      '<strong>Training</strong>: take a real image, pick a random step t, mix it with Gaussian noise (more noise at larger t) and train a network to predict the noise that was added. <strong>Generating</strong>: start from pure noise and remove a little of the predicted noise at each of many steps.',
      'Here an MLP denoiser with 100 steps made samples <strong>1.33</strong> from the nearest real digit, with all 10 digits present. At the last step the input is 99.7% noise. The same network also takes the digit label (or “no label”), which steps 8 and 9 use.',
      'Diffusion won text-to-image because training is a simple, stable regression, it covers the variety of the data, and it is easy to condition and to edit. 09 Diffusion Models covers the maths, noise schedules, fewer-step samplers and guidance.',
    ],
    example: { title: 'Training step', steps: [
      'Pick an image x₀ and a step t.',
      'x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · noise.',
      'Loss = (predicted noise − noise)².',
      'Repeat for many images and steps.',
    ] },
    note: { title: 'In AI', text: 'Stable Diffusion, SDXL, Flux, Imagen and DALL·E 2/3 are diffusion or the closely related flow-matching models. Their denoisers are U-Nets or Transformers (DiT) with text fed in through cross-attention.' },
    plain: [
      { term: 'denoiser', means: 'The network that predicts the noise in a noisy image.', everyday: 'Restoring a scratched photo.', ai: 'U-Net or DiT.' },
      { term: 'step (timestep)', means: 'How much noise has been added, from 0 (clean) to T (pure noise).', everyday: 'How foggy the window is.', ai: 't' },
    ],
    lines: part(6),
    facts: [
      { label: 'Steps', value: '100' },
      { label: 'Nearest real', value: '1.33', hot: true },
      { label: 'Digits missing', value: '0' },
      { label: 'Noise at step 100', value: '99.7%' },
    ],
    view: () => row(
      table({ title: 'four families, 500 samples', cols: ['nearest real', 'digits missing'],
        rows: [['1.14', '0'], ['1.43', '0'], ['1.44', '0'], ['1.33', '0']], lead: (i) => ['VAE', 'GAN (with fixes)', 'autoregressive', 'diffusion'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_DIF, 'python', 'diffusion_preview.py'), output(OUT_DIF, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Measuring',
    title: 'Measuring generators: FID, precision and recall',
    kind: 'Step',
    body: [
      'Nearest-image distance favours blurry averages, so image generators are compared with <strong>FID</strong> (Fréchet Inception Distance): pass real and generated images through a trained network, fit a Gaussian (mean and covariance) to each set of features, and measure the distance between the two Gaussians. Lower is better. Here the features come from the judge.',
      'Real held-out digits scored <strong>1.5</strong>, independent pixels 56.5, the VAE 15.0, the GAN 14.5, diffusion 15.8 and the autoregressive model <strong>5.5</strong>, the best at this tiny size. One number hides two different failures, so also report <strong>precision</strong> (share of samples that look like real ones) and <strong>recall</strong> (share of real variety the samples cover).',
      'The VAE had 92% precision but only <strong>48% recall</strong>: safe, blurry, average digits. Diffusion was balanced at 77% and 77%. For text-to-image, add a prompt-match score (step 8) and human ratings, since FID ignores the prompt.',
    ],
    example: { title: 'Evaluating a text-to-image model', steps: [
      'Quality and variety: FID against real images.',
      'Prompt match: CLIP score or VQA questions about the image.',
      'People: side-by-side preferences.',
      'Safety: test prompts that should be refused.',
    ] },
    note: { title: 'Watch out', text: 'FID depends on the number of images and the feature network: compare only numbers computed the same way (usually 50,000 images and Inception-v3). Numbers from different papers or tools often do not match.' },
    plain: [
      { term: 'FID', means: 'Distance between Gaussian fits of real and generated image features.', everyday: 'Comparing two crowds by average height and spread.', ai: 'Standard image metric.' },
      { term: 'precision / recall', means: 'Samples that look real / real variety that is covered.', everyday: 'Good dishes / how much of the cuisine you can cook.', ai: 'Quality vs coverage.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Real held-out', value: 'FID 1.5' },
      { label: 'Autoregressive', value: 'FID 5.5', hot: true },
      { label: 'VAE recall', value: '48%' },
      { label: 'Diffusion', value: 'FID 15.8, 77% / 77%' },
    ],
    view: () => row(
      table({ title: '297 images each', cols: ['FID', 'precision', 'recall'],
        rows: [['1.5', '91%', '91%'], ['56.5', '87%', '27%'], ['15.0', '92%', '48%'], ['14.5', '70%', '63%'], ['5.5', '70%', '94%'], ['15.8', '77%', '77%']], lead: (i) => ['real held-out', 'independent pixels', 'VAE', 'GAN', 'autoregressive', 'diffusion'][i], rowTone: (i) => (i === 4 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_FID, 'python', 'fid.py'), output(OUT_FID, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Conditioning',
    title: 'Conditioning: asking for a specific image',
    kind: 'Step',
    body: [
      'A useful generator makes what you ask for. <strong>Conditioning</strong> gives the model the request as an extra input during training and generation. The denoiser from step 6 was trained with the digit label, and with “no label” 10% of the time.',
      'Asked for each digit 50 times, the judge agreed <strong>98%</strong> of the time (worst digit, 1, at 90%). Without a label, samples matched a random requested digit 9% of the time, about chance. Conditioning also helped quality: 1.03 from the nearest real digit vs 1.33.',
      'Text-to-image is the same idea with a richer condition: a <strong>text encoder</strong> (CLIP or T5) turns the prompt into vectors, and the denoiser reads them through <strong>cross-attention</strong>. Training with no condition some of the time enables <strong>classifier-free guidance</strong>, covered in 09 Diffusion Models.',
    ],
    example: { title: 'Kinds of condition', steps: [
      'A class label: “digit 7”.',
      'Text: a prompt through a text encoder.',
      'An image: a sketch, edges or a pose (ControlNet).',
      'A mask: which region to change (step 9).',
    ] },
    note: { title: 'In AI', text: 'Prompt match for text-to-image is measured with a CLIP score (similarity between the image and prompt embeddings) or by asking a vision-language model questions about the image (09 Vision-Language Models).' },
    plain: [
      { term: 'conditioning', means: 'Giving the generator extra input about what to make.', everyday: 'Ordering from a menu instead of “surprise me”.', ai: 'Labels, text, images.' },
      { term: 'cross-attention', means: 'Attention from image positions to the text tokens.', everyday: 'Looking back at the brief while drawing.', ai: 'How the prompt reaches the denoiser.' },
    ],
    lines: part(8),
    facts: [
      { label: 'With the label', value: '98% match', hot: true },
      { label: 'Worst digit', value: '1, at 90%' },
      { label: 'Without', value: '9% (chance 10%)' },
      { label: 'Nearest real', value: '1.03 vs 1.33' },
    ],
    view: () => row(
      table({ title: 'judge agrees with the requested digit', cols: ['match', 'nearest real'],
        rows: [['98%', '1.03'], ['9%', '1.33']], lead: (i) => ['with the label', 'no label'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_COND, 'python', 'conditioning.py'), output(OUT_COND, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Editing',
    title: 'Editing: image-to-image and inpainting',
    kind: 'Step',
    body: [
      '<strong>Image-to-image</strong>: add part of the noise to a real image (the <strong>strength</strong>, from 0 to 1) and run only the remaining denoising steps. Low strength keeps the layout; high strength keeps little. At 0.2 the same digit survived 81% of the time, at 0.5 only 25%, at 0.8 12%.',
      'With a new condition, editing follows the request: asked to become an 8, 69% did at strength 0.2 and <strong>99%</strong> from 0.5. Picking the strength is the main control: enough to change what you want, little enough to keep the rest.',
      '<strong>Inpainting</strong> regenerates only a masked region: at every step the known pixels are put back (noised to the current level), so the model fills the hole to match them. For a 4 × 4 hole in the centre, the error in the hole was <strong>0.288</strong> vs 0.342 for filling it with the average image, and the result looked more real (1.38 vs 1.60).',
    ],
    example: { title: 'Editing tools', steps: [
      'Image-to-image: restyle a photo or sketch.',
      'Inpainting: remove or replace an object.',
      'Outpainting: extend the image past its border.',
      'Instruction editing: “make it night” (trained edit models).',
    ] },
    note: { title: 'Watch out', text: 'Editing real photos of real people raises consent and misuse issues. Products add filters, refuse some edits and attach provenance data (such as C2PA content credentials) that says an image was AI-made or edited.' },
    plain: [
      { term: 'strength', means: 'How much noise is added before denoising, 0 to 1.', everyday: 'How much of the old painting you sand off.', ai: 'img2img denoising strength.' },
      { term: 'inpainting', means: 'Generating only inside a masked region.', everyday: 'Repairing one tile of a mosaic.', ai: 'Mask-guided diffusion.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Strength 0.2', value: '81% same digit' },
      { label: 'Strength 0.5', value: '25% same, 99% → 8', hot: true },
      { label: 'Inpainting error', value: '0.288' },
      { label: 'Average fill', value: '0.342' },
    ],
    view: () => row(
      table({ title: '200 held-out digits', cols: ['same digit kept', 'asked → 8'],
        rows: [['81%', '69%'], ['25%', '99%'], ['12%', '99%']], lead: (i) => ['strength 0.2', 'strength 0.5', 'strength 0.8'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_EDIT, 'python', 'editing.py'), output(OUT_EDIT, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Speed',
    title: 'Speed, and why big models work in a latent space',
    kind: 'Step',
    body: [
      'Network passes set the cost. For 500 digits on this CPU: the VAE and GAN took <strong>0.3 ms</strong> (one pass), diffusion 271 ms (100 passes) and the autoregressive model <strong>5.7 s</strong> (64 passes on a growing sequence).',
      'At real sizes every pass is a big network, so models shrink what each pass touches. <strong>Latent diffusion</strong> runs in an autoencoder’s latent: 64 × 64 × 4 = 16,384 values instead of 786,432 pixels, <strong>48× fewer</strong>, and decodes to pixels once at the end.',
      'They also cut steps: about 20–50 with good samplers, and 1–4 with distilled “turbo” or consistency models, 12× fewer passes than 50. In a product you trade quality, speed and cost per image, often with a fast draft and a slower final render.',
    ],
    example: { title: 'Choosing a generator family', steps: [
      'Real-time, narrow domain (faces): GAN.',
      'General text-to-image, editing: latent diffusion.',
      'One model for text and images: image tokens.',
      'Compression, smooth latents: VAE.',
    ] },
    note: { title: 'In AI', text: 'Hosted image APIs bill per image and resolution; self-hosted SDXL needs about 8–12 GB of GPU memory. Diffusers (Hugging Face) is the usual Python library: StableDiffusionPipeline, num_inference_steps, guidance_scale, strength.' },
    plain: [
      { term: 'latent diffusion', means: 'Diffusion run on autoencoder latents instead of pixels.', everyday: 'Sketching small, then printing large.', ai: 'Stable Diffusion.' },
      { term: 'distillation', means: 'Training a fast model to copy a slow one.', everyday: 'A summary written from a long book.', ai: 'Few-step diffusion.' },
    ],
    lines: part(10),
    facts: [
      { label: 'VAE / GAN', value: '1 pass, 0.3 ms' },
      { label: 'Diffusion', value: '100 passes, 271 ms' },
      { label: 'Autoregressive', value: '64 passes, 5.7 s' },
      { label: 'Latent vs pixels', value: '48× fewer', hot: true },
    ],
    view: () => row(
      col(
        table({ title: '500 digits on a 4-core CPU', cols: ['passes', 'time'],
          rows: [['1', '0.3 ms'], ['1', '0.3 ms'], ['64', '5.7 s'], ['100', '271 ms']], lead: (i) => ['VAE', 'GAN', 'autoregressive', 'diffusion'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
        callout('Judge a generator on quality, variety and prompt match together, and on cost per image: latent space and fewer steps are how diffusion became fast enough to use.', 'hot'),
      ),
      col(codeBox(PY_SPEED, 'python', 'speed.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about image generation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 6 and 7 come up most: VAE vs GAN vs diffusion, mode collapse, diffusion in one minute, and how to evaluate generators. Be ready to compare the four families on quality, variety, speed and ease of training.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect the theory to product choices: which family or API you would use, how you would measure prompt match, and how you would handle safety and provenance.' },
    view: () => row(col(...IMG_QA.slice(0, 5)), col(...IMG_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is latent size; 2 is the VAE KL term; 3 is one diffusion noising jump; 4 is passes and time; 5 is FID in one dimension.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Load the full MNIST or Fashion-MNIST set (28 × 28) and train the VAE and the diffusion model from this lesson with a small CNN. Compute FID with the same feature network for both, and compare them at 10, 50 and 100 diffusion steps.' },
    lines: part(11),
    view: () => row(
      col(...IMG_PRACTICE_CARDS),
      col(
        codeBox(IMG_PY_PRACTICE, 'python', 'practice.py'),
        output(IMG_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
