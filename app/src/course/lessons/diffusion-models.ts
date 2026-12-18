// 09 · Diffusion Models: how diffusion turns noise into data, each idea run
// for real on small data. The forward noising process and the one-jump
// formula, noise schedules (linear vs cosine), the training loss,
// prediction targets (noise, clean data, v), DDPM and DDIM sampling with
// fewer steps, determinism and inversion, flow matching, classifier-free
// guidance, why the denoiser needs the step and what U-Nets and DiTs add,
// latent diffusion, and distillation to one step. 09 Image Generation
// compares diffusion with other generator families; this lesson goes deep.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0 and
// NumPy 2.5 on a 4-core CPU (run, not typed). The data is made in code:
// 2-D points in 8 tight clusters on a ring, so nothing is downloaded and
// every model trains in under a minute. The same ideas run at scale on
// image latents. Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_FORWARD = String.raw`# Diffusion, from the maths up. The forward process adds a little Gaussian noise at each of T steps:
#   x_t = sqrt(1 - beta_t) * x_{t-1} + sqrt(beta_t) * noise
# and because Gaussians add up, any step can be reached in one jump from the clean data x_0:
#   x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * noise,   abar_t = product of (1 - beta) up to t
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
# Toy data (2 numbers per point, so every model trains in seconds): 8 tight clusters on a ring.
CENTRES = torch.stack([torch.tensor([math.cos(a), math.sin(a)]) * 2 for a in torch.arange(8) * math.pi / 4])
def data(n, g=None, lab=None):
    lab = torch.randint(8, (n,), generator=g) if lab is None else lab
    return CENTRES[lab] + 0.15 * torch.randn(n, 2, generator=g), lab
real, real_lab = data(5000, torch.Generator().manual_seed(1))
def precision(x): return ((x[:, None] - CENTRES).norm(dim=-1).min(1).values < 0.45).float().mean().item()   # lands on a cluster
def coverage(x):                                       # clusters holding at least 2% of samples
    near = (x[:, None] - CENTRES).norm(dim=-1).argmin(1); return int((torch.bincount(near, minlength=8) >= 0.02 * len(x)).sum())
def swd(x, y=real, k=64):                              # sliced distance: compare sorted 1-D projections, 0 = same
    g = torch.Generator().manual_seed(0); d = F.normalize(torch.randn(k, 2, generator=g), dim=1); n = min(len(x), len(y))
    return (torch.sort(x[:n] @ d.T, 0).values - torch.sort(y[:n] @ d.T, 0).values).abs().mean().item()
def report(name, x, extra=''):
    print(f'{name:<30} on a cluster {precision(x):5.1%}, clusters {coverage(x)}/8, distance {swd(x):.3f}{extra}')
report('real data (another sample)', data(5000, torch.Generator().manual_seed(2))[0])
report('pure noise N(0, 1)', torch.randn(5000, 2))
T = 1000; betas = torch.linspace(1e-4, 0.02, T); abar = torch.cumprod(1 - betas, 0)
x = real.clone(); g = torch.Generator().manual_seed(3)
for t in range(T):
    x = (1 - betas[t]).sqrt() * x + betas[t].sqrt() * torch.randn(x.shape, generator=g)
    if t + 1 in (100, 500):
        jump = abar[t].sqrt() * real + (1 - abar[t]).sqrt() * torch.randn(real.shape, generator=g)
        print(f'after {t + 1:>4} steps: step by step spread {x.std():.3f}, one jump {jump.std():.3f}; '
              f'signal kept sqrt(abar) {abar[t].sqrt():.3f}')
print(f'after {T} steps: signal kept {abar[-1].sqrt():.4f}; distance from N(0, 1) {swd(x, torch.randn(5000, 2)):.3f}')`;
const OUT_FORWARD = String.raw`real data (another sample)     on a cluster 99.1%, clusters 8/8, distance 0.033
pure noise N(0, 1)             on a cluster 11.7%, clusters 8/8, distance 0.497
after  100 steps: step by step spread 1.385, one jump 1.386; signal kept sqrt(abar) 0.947
after  500 steps: step by step spread 1.044, one jump 1.030; signal kept sqrt(abar) 0.280
after 1000 steps: signal kept 0.0064; distance from N(0, 1) 0.029`;
const PY_SCHEDULE = String.raw`# The noise schedule decides how fast the signal fades. Linear betas (the first DDPM paper) wipe out
# the data early; the cosine schedule (Nichol and Dhariwal, 2021) fades it evenly.
def cosine_abar(T, s=0.008):
    f = torch.cos(((torch.arange(T + 1) / T + s) / (1 + s)) * math.pi / 2) ** 2
    return (f[1:] / f[0]).clamp(min=1e-5)
schedules = {'linear': abar, 'cosine': cosine_abar(T)}
for name, ab in schedules.items():
    kept = [f'{ab[int(T * q) - 1].sqrt():.2f}' for q in (0.25, 0.5, 0.75)]
    snr = ab / (1 - ab)
    print(f'{name:<6}: signal kept at 25/50/75% of the steps {", ".join(kept)}; steps with signal under 0.1: '
          f'{int((ab.sqrt() < 0.1).sum())} of {T}; log-SNR from {snr[0].log():.1f} to {snr[-1].log():.1f}')`;
const OUT_SCHEDULE = String.raw`linear: signal kept at 25/50/75% of the steps 0.72, 0.28, 0.06; steps with signal under 0.1: 327 of 1000; log-SNR from 9.2 to -10.1
cosine: signal kept at 25/50/75% of the steps 0.92, 0.70, 0.38; steps with signal under 0.1: 65 of 1000; log-SNR from 10.1 to -11.5`;
const PY_TRAIN = String.raw`# Training: pick a data point, a random step t and fresh noise; jump to x_t; teach a network to predict
# the noise. The loss is plain squared error. One network serves every t, so it is told t.
class Net(nn.Module):
    def __init__(self, dim=2, width=256, use_t=True, n_lab=0):
        super().__init__(); self.use_t = use_t; self.lab = nn.Embedding(n_lab + 1, 32) if n_lab else None
        self.net = nn.Sequential(nn.Linear(dim + 32 * use_t + 32 * bool(n_lab), width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))
    def forward(self, x, t, lab=None):              # t is a number from 0 to 1
        h = [x]
        if self.use_t: f = torch.exp(-math.log(1000) * torch.arange(16) / 16) * t[:, None] * 1000; h += [f.sin(), f.cos()]
        if self.lab is not None: h.append(self.lab(lab))
        return self.net(torch.cat(h, 1))
def train(pred='eps', ab=abar, steps=12000, use_t=True, labels=False, make=None, dim=2, seed=0):
    torch.manual_seed(seed); m = Net(dim, use_t=use_t, n_lab=8 if labels else 0)
    opt = torch.optim.Adam(m.parameters(), 1e-3); g = torch.Generator().manual_seed(seed); n = len(ab)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)      # learning rate eases to 0
    for step in range(steps):
        x0, lab = data(512, g) if make is None else make(g)
        t = torch.randint(n, (512,), generator=g); eps = torch.randn(x0.shape, generator=g); a = ab[t, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        target = {'eps': eps, 'x0': x0, 'v': a.sqrt() * eps - (1 - a).sqrt() * x0}[pred]
        if labels: lab = torch.where(torch.rand(512, generator=g) < 0.1, 8, lab)          # 8 = no label
        loss = F.mse_loss(m(xt, t / n, lab if labels else None), target); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.pred, m.ab = pred, ab; return m
def predict(m, x, t, lab=None, w=1.0):                 # -> (guess of x0, guess of noise) whatever m predicts
    tt = torch.full((len(x),), t / len(m.ab)); out = m(x, tt, lab)
    if w != 1.0: out0 = m(x, tt, torch.full((len(x),), 8)); out = out0 + w * (out - out0)   # guidance
    a = m.ab[t]
    if m.pred == 'eps': eps = out; x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
    elif m.pred == 'x0': x0 = out; eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
    else: x0 = a.sqrt() * x - (1 - a).sqrt() * out; eps = (1 - a).sqrt() * x + a.sqrt() * out
    return x0, eps
def sample(m, n=5000, steps=None, eta=1.0, lab=None, w=1.0, seed=0, x=None):
    # DDIM update from step t to an earlier step s. eta = 1: fresh noise each step (DDPM-like);
    # eta = 0: no fresh noise, a deterministic path. steps < T: skip steps evenly.
    N = len(m.ab); steps = steps or N; g = torch.Generator().manual_seed(seed)
    ts = torch.linspace(N - 1, 0, steps).round().long().tolist(); x = torch.randn(n, 2, generator=g) if x is None else x
    with torch.no_grad():
        for i, t in enumerate(ts):
            x0, eps = predict(m, x, t, lab, w)
            if i == len(ts) - 1: return x0
            s = ts[i + 1]; a_t, a_s = m.ab[t], m.ab[s]
            sig = eta * ((1 - a_s) / (1 - a_t) * (1 - a_t / a_s)).sqrt()
            x = a_s.sqrt() * x0 + (1 - a_s - sig ** 2).sqrt() * eps + sig * torch.randn(x.shape, generator=g)
t0 = time.time(); m_eps = train('eps'); print(f'trained in {time.time() - t0:.0f} s')
t0 = time.time(); x = sample(m_eps); report('DDPM, 1,000 steps', x, f', {time.time() - t0:.1f} s')`;
const OUT_TRAIN = String.raw`trained in 50 s
DDPM, 1,000 steps              on a cluster 97.4%, clusters 8/8, distance 0.030, 9.9 s`;
const PY_TARGET = String.raw`# What should the network predict? The noise (eps, DDPM), the clean data (x0), or v, a mix of both
# (v = sqrt(abar) * noise - sqrt(1 - abar) * x0). Same data, same budget; also eps with the cosine schedule.
models = {'eps, linear': m_eps, 'x0, linear': train('x0'), 'v, linear': train('v'), 'eps, cosine': train('eps', schedules['cosine'])}
for name, m in models.items():
    a, b = sample(m, steps=1000), sample(m, steps=10, eta=0)
    print(f'{name:<12} 1,000 steps: on a cluster {precision(a):5.1%}, distance {swd(a):.3f} | '
          f'10 steps: on a cluster {precision(b):5.1%}, distance {swd(b):.3f}')`;
const OUT_TARGET = String.raw`eps, linear  1,000 steps: on a cluster 97.4%, distance 0.030 | 10 steps: on a cluster 82.5%, distance 0.098
x0, linear   1,000 steps: on a cluster 98.4%, distance 0.077 | 10 steps: on a cluster 82.1%, distance 0.067
v, linear    1,000 steps: on a cluster 97.7%, distance 0.029 | 10 steps: on a cluster 83.1%, distance 0.071
eps, cosine  1,000 steps: on a cluster 98.1%, distance 0.025 | 10 steps: on a cluster 87.7%, distance 0.136`;
const PY_SAMPLER = String.raw`# Fewer steps. The model was trained on all 1,000 steps, but sampling can jump between far-apart steps.
# DDPM-style (eta = 1) adds fresh noise at every jump; DDIM (2020, eta = 0) adds none, so its path is fixed.
for steps in (1000, 100, 20, 10, 5):
    for eta, name in ((1.0, 'DDPM-style'), (0.0, 'DDIM')):
        t0 = time.time(); x = sample(m_eps, steps=steps, eta=eta)
        report(f'{name:<10} {steps:>4} steps', x, f', {time.time() - t0:.2f} s')
# What DDIM really buys: the same start noise always gives the same sample, and the path runs backwards.
z = torch.randn(5, 2, generator=torch.Generator().manual_seed(7))
a1, a2 = sample(m_eps, steps=50, eta=0.0, x=z.clone()), sample(m_eps, steps=50, eta=0.0, x=z.clone())
b1, b2 = sample(m_eps, steps=50, eta=1.0, x=z.clone(), seed=1), sample(m_eps, steps=50, eta=1.0, x=z.clone(), seed=2)
print(f'same noise twice: DDIM moves {(a1 - a2).norm(dim=1).max():.4f}, DDPM-style moves {(b1 - b2).norm(dim=1).mean():.3f}')
def invert(m, x0, steps=50):                       # run the DDIM path from data back to noise
    N = len(m.ab); ts = torch.linspace(0, N - 1, steps).round().long().tolist(); x = x0.clone()
    with torch.no_grad():
        for t, s in zip(ts[:-1], ts[1:]):
            _, eps = predict(m, x, t); x0g = (x - (1 - m.ab[t]).sqrt() * eps) / m.ab[t].sqrt()
            x = m.ab[s].sqrt() * x0g + (1 - m.ab[s]).sqrt() * eps
    return x
pts, _ = data(200, torch.Generator().manual_seed(3)); zz = invert(m_eps, pts)
back = sample(m_eps, steps=50, eta=0.0, x=zz)
print(f'invert 200 real points to noise and back: mean error {(back - pts).norm(dim=1).mean():.3f} (cluster spread 0.15)')`;
const OUT_SAMPLER = String.raw`DDPM-style 1000 steps          on a cluster 97.4%, clusters 8/8, distance 0.030, 10.25 s
DDIM       1000 steps          on a cluster 95.9%, clusters 8/8, distance 0.050, 10.02 s
DDPM-style  100 steps          on a cluster 97.5%, clusters 8/8, distance 0.031, 1.02 s
DDIM        100 steps          on a cluster 95.3%, clusters 8/8, distance 0.053, 0.96 s
DDPM-style   20 steps          on a cluster 91.8%, clusters 8/8, distance 0.052, 0.20 s
DDIM         20 steps          on a cluster 91.2%, clusters 8/8, distance 0.065, 0.20 s
DDPM-style   10 steps          on a cluster 79.4%, clusters 8/8, distance 0.079, 0.13 s
DDIM         10 steps          on a cluster 82.5%, clusters 8/8, distance 0.098, 0.12 s
DDPM-style    5 steps          on a cluster 28.1%, clusters 8/8, distance 0.347, 0.05 s
DDIM          5 steps          on a cluster 34.0%, clusters 8/8, distance 0.319, 0.05 s
same noise twice: DDIM moves 0.0000, DDPM-style moves 3.223
invert 200 real points to noise and back: mean error 0.037 (cluster spread 0.15)`;
const PY_FLOW = String.raw`# Flow matching / rectified flow (2022): drop the schedule maths. Draw a straight line from data x0 (t = 0)
# to noise z (t = 1): x_t = (1 - t) * x0 + t * z. Teach a network the velocity along it, v = z - x0.
# Sampling walks back from noise to data with plain Euler steps. Stable Diffusion 3 and Flux train this way.
def train_flow(steps=12000, seed=0):
    torch.manual_seed(seed); m = Net(2); opt = torch.optim.Adam(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        x0, _ = data(512, g); z = torch.randn(x0.shape, generator=g); t = torch.rand(512, generator=g)
        xt = (1 - t[:, None]) * x0 + t[:, None] * z
        loss = F.mse_loss(m(xt, t), z - x0); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m
def flow_sample(m, n=5000, steps=50, seed=0, x=None, path=False):
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, 2, generator=g) if x is None else x; ts = torch.linspace(1, 0, steps + 1); xs = [x]
    with torch.no_grad():
        for t, s in zip(ts[:-1], ts[1:]):
            x = x + (s - t) * m(x, torch.full((len(x),), float(t))); xs.append(x)
    return (x, xs) if path else x
t0 = time.time(); m_flow = train_flow(); print(f'flow model trained in {time.time() - t0:.0f} s')
for steps in (100, 20, 10, 4, 2):
    a, b = flow_sample(m_flow, steps=steps), sample(m_eps, steps=steps, eta=0.0)
    print(f'{steps:>3} steps: flow on a cluster {precision(a):5.1%}, distance {swd(a):.3f} | '
          f'DDIM on a cluster {precision(b):5.1%}, distance {swd(b):.3f}')
# How straight are the paths? Path length divided by the straight distance from start to end; 1.00 = a line.
_, xs = flow_sample(m_flow, n=2000, steps=100, path=True)
length = sum((b - a).norm(dim=1) for a, b in zip(xs[:-1], xs[1:])); direct = (xs[-1] - xs[0]).norm(dim=1)
print(f'flow paths: length / straight distance {(length / direct).mean():.3f} on average')`;
const OUT_FLOW = String.raw`flow model trained in 50 s
100 steps: flow on a cluster 97.2%, distance 0.038 | DDIM on a cluster 95.3%, distance 0.053
 20 steps: flow on a cluster 95.8%, distance 0.046 | DDIM on a cluster 91.2%, distance 0.065
 10 steps: flow on a cluster 93.4%, distance 0.059 | DDIM on a cluster 82.5%, distance 0.098
  4 steps: flow on a cluster 80.3%, distance 0.094 | DDIM on a cluster 13.6%, distance 0.529
  2 steps: flow on a cluster 18.3%, distance 0.410 | DDIM on a cluster 10.1%, distance 0.865
flow paths: length / straight distance 1.857 on average`;
const PY_CFG = String.raw`# Conditioning and classifier-free guidance (CFG). Train ONE model with the label, but hide the label 10%
# of the time (label 8 = "none"). At sampling, push away from the unlabelled guess:
#   out = out_uncond + w * (out_label - out_uncond).  w = 1 is plain conditioning, w > 1 is guidance.
t0 = time.time(); m_lab = train('eps', labels=True); print(f'labelled model trained in {time.time() - t0:.0f} s')
ask = torch.arange(5000) % 8                           # ask for each cluster equally
for w in (0.0, 1.0, 2.0, 4.0, 8.0):
    x = sample(m_lab, steps=100, eta=0.0, lab=ask, w=w)
    right = ((x[:, None] - CENTRES).norm(dim=-1).argmin(1) == ask).float().mean()
    spread = (x - CENTRES[ask]).norm(dim=1).median()
    print(f'guidance w = {w:<3}: asked cluster {right:6.1%}, median distance from its centre {spread:.3f} (real data 0.177)')`;
const OUT_CFG = String.raw`labelled model trained in 56 s
guidance w = 0.0: asked cluster  13.2%, median distance from its centre 2.846 (real data 0.177)
guidance w = 1.0: asked cluster 100.0%, median distance from its centre 0.160 (real data 0.177)
guidance w = 2.0: asked cluster 100.0%, median distance from its centre 0.151 (real data 0.177)
guidance w = 4.0: asked cluster 100.0%, median distance from its centre 0.319 (real data 0.177)
guidance w = 8.0: asked cluster 100.0%, median distance from its centre 2.266 (real data 0.177)`;
const PY_DENOISER = String.raw`# The denoiser must be told the step t. The same noisy point means something different at t = 50
# (almost clean, nudge it a little) and t = 950 (almost pure noise, guess the whole picture).
t0 = time.time(); m_not = train('eps', use_t=False); print(f'model without t trained in {time.time() - t0:.0f} s')
for name, m in (('told t', m_eps), ('not told t', m_not)):
    x = sample(m, steps=100, eta=0.0); report(name, x)
# Real image models are the same loop with a bigger denoiser: a U-Net (Stable Diffusion 1.5, SDXL) or a
# Diffusion Transformer, DiT (Stable Diffusion 3, Flux, Sora), with t and the text fed into every block.
n_par = sum(p.numel() for p in m_eps.parameters())
print(f'this toy denoiser: {n_par:,} parameters; Stable Diffusion 1.5 U-Net: about 860,000,000')`;
const OUT_DENOISER = String.raw`model without t trained in 44 s
told t                         on a cluster 95.3%, clusters 8/8, distance 0.053
not told t                     on a cluster 85.2%, clusters 8/8, distance 0.118
this toy denoiser: 141,058 parameters; Stable Diffusion 1.5 U-Net: about 860,000,000`;
const PY_LATENT = String.raw`# Latent diffusion (Stable Diffusion, 2022): do not diffuse the raw pixels. First squeeze the data with an
# autoencoder, diffuse in the small latent, then decode. Toy version: our 2-D ring hidden in 64 numbers.
g = torch.Generator().manual_seed(5); W = torch.linalg.qr(torch.randn(64, 64, generator=g))[0][:, :2].T   # 2 -> 64
def make64(g):
    x, lab = data(512, g); return x @ W + 0.02 * torch.randn(512, 64, generator=g), lab
big = real[:4000] @ W + 0.02 * torch.randn(4000, 64, generator=torch.Generator().manual_seed(6))
mean = big.mean(0); U, S, V = torch.linalg.svd(big - mean, full_matrices=False); enc = V[:2].T      # "autoencoder": PCA
print(f'PCA keeps {(S[:2] ** 2).sum() / (S ** 2).sum():.1%} of the variance in 2 of 64 numbers')
def make_lat(g):
    x, lab = make64(g); return (x - mean) @ enc, lab
def sample_dim(m, dim, n=5000, steps=100):            # DDIM in any dimension
    N = len(m.ab); ts = torch.linspace(N - 1, 0, steps).round().long().tolist(); x = torch.randn(n, dim, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        for i, t in enumerate(ts):
            x0, eps = predict(m, x, t)
            if i == len(ts) - 1: return x0
            x = m.ab[ts[i + 1]].sqrt() * x0 + (1 - m.ab[ts[i + 1]]).sqrt() * eps
t0 = time.time(); m64 = train('eps', make=make64, dim=64, steps=6000); t64 = time.time() - t0
t0 = time.time(); mlat = train('eps', make=make_lat, dim=2, steps=6000); tlat = time.time() - t0
pix = sample_dim(m64, 64) @ W.T                        # read the 2-D picture back out of 64 numbers
lat = ((sample_dim(mlat, 2) @ enc.T) + mean) @ W.T     # decode the latent, then read it the same way
report(f'diffuse all 64 numbers ({t64:.0f} s)', pix)
report(f'diffuse the 2-number latent ({tlat:.0f} s)', lat)
print(f'numbers the denoiser handles per sample: 64 vs 2 ({64 // 2}x fewer); a 512x512 image: 786,432 pixels vs a 64x64x4 latent 16,384 (48x fewer)')`;
const OUT_LATENT = String.raw`PCA keeps 99.4% of the variance in 2 of 64 numbers
diffuse all 64 numbers (28 s)  on a cluster 15.5%, clusters 8/8, distance 0.373
diffuse the 2-number latent (23 s) on a cluster 92.7%, clusters 8/8, distance 0.030
numbers the denoiser handles per sample: 64 vs 2 (32x fewer); a 512x512 image: 786,432 pixels vs a 64x64x4 latent 16,384 (48x fewer)`;
const PY_DISTILL = String.raw`# Distillation: a slow many-step teacher trains a fast student. Record where the teacher's deterministic
# DDIM path takes each start noise, then teach a student to jump there in ONE step. SDXL-Turbo, LCM and
# consistency models are more careful versions of this idea.
g = torch.Generator().manual_seed(11); Z = torch.randn(40000, 2, generator=g)
t0 = time.time(); X = sample(m_eps, n=40000, steps=50, eta=0.0, x=Z.clone()); t_teach = time.time() - t0
torch.manual_seed(0); student = Net(2, use_t=False); opt = torch.optim.Adam(student.parameters(), 1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 8000); gi = torch.Generator().manual_seed(12)
t0 = time.time()
for step in range(8000):
    i = torch.randint(40000, (512,), generator=gi)
    loss = F.mse_loss(student(Z[i], None), X[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
print(f'student trained on {len(Z):,} teacher pairs in {time.time() - t0:.0f} s (making the pairs took {t_teach:.0f} s)')
z = torch.randn(5000, 2, generator=torch.Generator().manual_seed(0))
for name, f in (('teacher, 50 steps', lambda: sample(m_eps, steps=50, eta=0.0, x=z.clone())),
                ('teacher, 1 step', lambda: sample(m_eps, steps=1, eta=0.0, x=z.clone())),
                ('student, 1 step', lambda: student(z, None).detach())):
    t0 = time.time(); x = f(); report(name, x, f', {1000 * (time.time() - t0):.0f} ms')`;
const OUT_DISTILL = String.raw`student trained on 40,000 teacher pairs in 29 s (making the pairs took 4 s)
teacher, 50 steps              on a cluster 94.4%, clusters 8/8, distance 0.054, 378 ms
teacher, 1 step                on a cluster  9.7%, clusters 8/8, distance 0.879, 7 ms
student, 1 step                on a cluster 92.5%, clusters 8/8, distance 0.055, 14 ms`;
const DIF_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Linear schedule, betas from 0.0001 to 0.02 over 1,000 steps: how much signal is left at steps 250, 500, 1000?
T = 1000; ab = 1.0; kept = {}
for t in range(T):
    beta = 0.0001 + (0.02 - 0.0001) * t / (T - 1); ab *= 1 - beta
    if t + 1 in (250, 500, 1000): kept[t + 1] = ab ** 0.5
print('P1 signal kept sqrt(abar): ' + ', '.join(f'step {k} {v:.4f}' for k, v in kept.items()))

# P2. One jump forward, then undo it with a perfect noise guess
x0, abar, eps = 2.0, 0.25, -1.0
xt = abar ** 0.5 * x0 + (1 - abar) ** 0.5 * eps
back = (xt - (1 - abar) ** 0.5 * eps) / abar ** 0.5
print(f'P2 x_t = {xt:.3f}; x0 recovered from x_t and the noise = {back:.3f}')

# P3. Classifier-free guidance on one number
uncond, cond = 0.20, 0.50
for w in (0, 1, 4, 8):
    print(f'P3 w = {w}: guided output {uncond + w * (cond - uncond):.2f}')

# P4. Sampling cost: 0.08 s per denoiser call on one GPU
for name, steps, calls in (('50 steps with CFG', 50, 2), ('50 steps, no CFG', 50, 1), ('4 steps, distilled', 4, 1)):
    sec = steps * calls * 0.08
    print(f'P4 {name}: {steps * calls} calls, {sec:.2f} s per image, {60 / sec:.0f} images a minute')

# P5. Latent diffusion size: a 1024 x 1024 RGB image vs a latent shrunk 8x per side with 4 channels, 2 x 2 patches
pix = 1024 * 1024 * 3; lat = (1024 // 8) * (1024 // 8) * 4; tokens = (1024 // 8 // 2) ** 2
print(f'P5 pixels {pix:,}; latent {lat:,} ({pix // lat}x fewer); DiT tokens {tokens:,}, attention pairs {tokens ** 2:,}')`;
const DIF_OUT_PRACTICE = String.raw`P1 signal kept sqrt(abar): step 250 0.7239, step 500 0.2803, step 1000 0.0064
P2 x_t = 0.134; x0 recovered from x_t and the noise = 2.000
P3 w = 0: guided output 0.20
P3 w = 1: guided output 0.50
P3 w = 4: guided output 1.40
P3 w = 8: guided output 2.60
P4 50 steps with CFG: 100 calls, 8.00 s per image, 8 images a minute
P4 50 steps, no CFG: 50 calls, 4.00 s per image, 15 images a minute
P4 4 steps, distilled: 4 calls, 0.32 s per image, 188 images a minute
P5 pixels 3,145,728; latent 65,536 (48x fewer); DiT tokens 4,096, attention pairs 16,777,216`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the forward process', PY_FORWARD],
  ['noise schedules', PY_SCHEDULE],
  ['training and sampling', PY_TRAIN],
  ['prediction targets', PY_TARGET],
  ['DDPM and DDIM sampling', PY_SAMPLER],
  ['flow matching', PY_FLOW],
  ['classifier-free guidance', PY_CFG],
  ['the denoiser needs t', PY_DENOISER],
  ['latent diffusion', PY_LATENT],
  ['distillation to one step', PY_DISTILL],
  ['practice: solutions', DIF_PY_PRACTICE],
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

const DIF_QA = [
  card('1. What is a diffusion model, in one breath?', 'A generator trained to undo noise. The forward process adds a little Gaussian noise over many steps until data becomes pure noise; a network learns to predict the noise at any step; sampling starts from random noise and removes it step by step. Here 1,000 steps of the linear schedule left 0.0064 of the signal, and the noised data sat 0.029 from a pure Gaussian (step 1).'),
  card('2. Why can training jump straight to any step t?', 'Because Gaussian noise adds up to Gaussian noise: x_t = sqrt(abar_t) x_0 + sqrt(1 − abar_t) ε, where abar_t is the product of (1 − β) up to t. Adding noise step by step and in one jump gave the same spread (1.385 vs 1.386 after 100 steps, step 1). So each training example picks a random t and needs one network call, not t of them.'),
  card('3. What is the noise schedule and why does it matter?', 'It sets how fast the signal fades. Linear betas (DDPM) keep only 0.28 of the signal half-way and leave 327 of 1,000 steps with almost nothing left, so training spends a third of its effort on near-pure noise. The cosine schedule keeps 0.70 half-way, with 65 such steps (step 2). Newer work describes schedules by signal-to-noise ratio.'),
  card('4. What is the training loss?', 'Plain squared error between the true noise and the network’s guess, at a random step t, with t given to the network: loss = ‖ε − ε_θ(x_t, t)‖². It is a simplified version of a variational bound. Trained this way, the toy model put 97.4% of samples on a cluster with all 8 clusters covered (step 3).'),
  card('5. Predict the noise, the clean data or v?', 'All three hold the same information and convert into each other. ε (DDPM) is the classic choice; x0 is easy to read but was blurrier at 1,000 steps here (distance 0.077 vs 0.030); v = sqrt(abar) ε − sqrt(1 − abar) x0 behaves well at every noise level (0.029) and is used in many video and distilled models (step 4). In an interview, say they are equivalent targets that weight the noise levels differently.'),
  card('6. DDPM vs DDIM: what is the difference?', 'Same trained network, different update. DDPM adds fresh noise at every step; DDIM adds none, so the path from noise to sample is fixed. Both can skip steps: 100 steps matched 1,000 here (97.5% and 95.3% on a cluster). DDIM’s real gifts are determinism (same noise, same sample: it moved 0.0000 against 3.2 for DDPM) and inversion (data to noise and back with error 0.037, step 5). Inversion powers image editing.'),
  card('7. What is flow matching, and why do new models use it?', 'Draw a straight line from data to noise, x_t = (1 − t) x0 + t z, and learn the velocity z − x0. Sampling is a few Euler steps back along it. It needs no schedule maths and works with fewer steps: at 4 steps it kept 80.3% on a cluster against 13.6% for DDIM (step 6). Stable Diffusion 3 and Flux are trained this way. Rectified flow re-trains on its own pairs to make the paths straighter still.'),
  card('8. How does classifier-free guidance work, and what does the guidance scale do?', 'Train one model with and without the condition (drop it about 10% of the time). At sampling, out = out_uncond + w (out_cond − out_uncond). Here w = 0 hit the asked cluster 13.2% of the time (chance), w = 1 and 2 hit it 100% with real-looking spread (0.160, 0.151); w = 8 overshot to 2.266 from the centre (step 7). In images, high w gives over-saturated, less varied pictures. It costs two network calls per step.'),
  card('9. Why latent diffusion?', 'Pixels are huge and mostly predictable detail. An autoencoder squeezes the image (8× per side, 4 channels: 48× fewer numbers for a 512 × 512 image), diffusion runs in that latent, and the decoder restores detail. With the same training budget, diffusing all 64 numbers of the toy data put 15.5% on a cluster; diffusing a 2-number latent put 92.7% (step 9). Stable Diffusion, Sora and most video models are latent.'),
  card('10. How do models generate in 1 to 4 steps?', 'Distillation: a many-step teacher shows a student where its path ends, and the student learns to jump there. Here a one-step student reached 92.5% on a cluster, against 94.4% for the 50-step teacher and 9.7% for the teacher forced into 1 step (step 10). Progressive distillation, consistency models, LCM and adversarial distillation (SDXL-Turbo) are refinements; the price is some quality and diversity.'),
];

const DIF_PRACTICE_CARDS = [
  card('P1. Signal kept', 'Linear schedule, betas from 0.0001 to 0.02 over 1,000 steps. Without numpy, compute sqrt(abar) at steps 250, 500 and 1,000.'),
  card('P2. One jump and back', 'x0 = 2.0, abar = 0.25 and the noise drawn is −1.0. Compute x_t, then recover x0 from x_t and that noise.'),
  card('P3. Guidance by hand', 'The unconditional output is 0.20 and the conditional one is 0.50. What is the guided output for w = 0, 1, 4 and 8?'),
  card('P4. Sampling cost', 'One denoiser call takes 0.08 s on your GPU. Compare 50 steps with CFG, 50 steps without, and a 4-step distilled model: calls, seconds and images a minute.'),
  card('P5. Latent size', 'A 1024 × 1024 RGB image versus a latent 8× smaller per side with 4 channels, cut into 2 × 2 patches for a DiT. How many numbers, how many times fewer, how many tokens and attention pairs?'),
  card('Say it out loud', 'In one minute: “How does Stable Diffusion turn a prompt into an image, from noise to pixels?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-diffusion-models',
  code,
  factsTitle: 'Diffusion models',
  factsFoot: 'Diffusion adds Gaussian noise to data step by step and trains a network to predict it. Sampling removes noise from pure randomness, guided by text through classifier-free guidance. Latent spaces, better samplers, flow matching and distillation make it fast enough to ship.',
  steps: [
  {
    label: 'Forward',
    title: 'Turning data into noise, one small step at a time',
    kind: 'Concept',
    body: [
      'A diffusion model learns to reverse a process that is easy to run forwards. The <strong>forward process</strong> takes a data point and, over T steps (1,000 here), mixes in a little Gaussian noise each time: x<sub>t</sub> = √(1 − β<sub>t</sub>) · x<sub>t−1</sub> + √β<sub>t</sub> · noise. The β values are the <strong>noise schedule</strong>.',
      'The key trick: Gaussian noise added many times is still Gaussian, so any step can be reached in <strong>one jump</strong>: x<sub>t</sub> = √ᾱ<sub>t</sub> · x<sub>0</sub> + √(1 − ᾱ<sub>t</sub>) · noise, where ᾱ<sub>t</sub> is the product of (1 − β) up to t. Step by step and in one jump gave the same spread: <strong>1.385 vs 1.386</strong> after 100 steps.',
      'After 1,000 steps only <strong>0.0064</strong> of the signal is left, and the cloud of points sits 0.029 from a pure Gaussian. That is why sampling can start from random noise. The toy data: 8 tight clusters on a ring. Every model is judged by how many samples land on a cluster, how many clusters it covers, and a distance to real data (0 = same).',
    ],
    example: { title: 'The whole idea', steps: [
      'Forward: add noise until data is pure noise.',
      'Train: predict the noise that was added.',
      'Sample: start from noise, remove it bit by bit.',
      'Decode: turn the result into pixels.',
    ] },
    note: { title: 'In AI', text: 'Image models run this on pictures or picture latents, not 2-D points, but the maths is the same line of code: x_t = sqrt(abar) * x0 + sqrt(1 - abar) * noise.' },
    plain: [
      { term: 'forward process', means: 'The fixed recipe that turns data into noise.', everyday: 'A drop of ink spreading in water.', ai: 'Has no parameters to learn.' },
      { term: 'ᾱ (alpha bar)', means: 'How much of the original signal is left at step t, squared.', everyday: 'How much of a photo you can still see through fog.', ai: 'abar in code.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Steps T', value: '1,000' },
      { label: 'Step by step vs one jump', value: '1.385 vs 1.386', hot: true },
      { label: 'Signal left at the end', value: '0.0064' },
      { label: 'Distance from a Gaussian', value: '0.029' },
    ],
    view: () => row(
      table({ title: 'the noise takes over', cols: ['signal kept', 'spread'],
        rows: [['1.000', 'data'], ['0.947', '1.385'], ['0.280', '1.044'], ['0.006', '≈ Gaussian']], lead: (i) => ['step 0', 'step 100', 'step 500', 'step 1,000'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_FORWARD, 'python', 'forward_process.py'), output(OUT_FORWARD, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 || i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Schedule',
    title: 'The noise schedule decides how fast the signal fades',
    kind: 'Step',
    body: [
      'The first DDPM paper (2020) used <strong>linear</strong> betas from 0.0001 to 0.02. Signal kept at a quarter, half and three quarters of the way: <strong>0.72, 0.28, 0.06</strong>. A third of the steps (327 of 1,000) have less than 0.1 of the signal left, so a third of training is spent on near-pure noise.',
      'The <strong>cosine</strong> schedule (Nichol and Dhariwal, 2021) fades the signal evenly: <strong>0.92, 0.70, 0.38</strong>, with only 65 near-empty steps. The model then spends its effort where the picture is actually being formed.',
      'A cleaner way to compare schedules is the <strong>signal-to-noise ratio</strong>, SNR = ᾱ / (1 − ᾱ). Both schedules run log-SNR from about +10 to −10; they differ in how they spend the steps in between. Higher-resolution images need more noise to hide them, so big models shift the schedule toward noise.',
    ],
    example: { title: 'What a schedule sets', steps: [
      'Where training spends its effort.',
      'How clean the start of sampling is.',
      'How well few-step sampling works.',
      'Usually picked by log-SNR range.',
    ] },
    note: { title: 'Interview tip', text: 'If asked why cosine beat linear, say: the linear schedule destroys information too early, wasting steps on pure noise; cosine spreads the destruction evenly across the steps.' },
    plain: [
      { term: 'noise schedule', means: 'The list of how much noise is added at each step.', everyday: 'A dimmer switch turned on a timetable.', ai: 'betas or abar.' },
      { term: 'SNR', means: 'Signal-to-noise ratio: how much signal there is compared with noise.', everyday: 'A voice against background chatter.', ai: 'abar / (1 − abar).' },
    ],
    lines: part(2),
    facts: [
      { label: 'Linear, half-way', value: '0.28 signal' },
      { label: 'Cosine, half-way', value: '0.70 signal', hot: true },
      { label: 'Near-empty steps', value: '327 vs 65' },
      { label: 'log-SNR range', value: 'about +10 to −10' },
    ],
    view: () => row(
      table({ title: 'signal kept along the way', cols: ['25%', '50%', '75%'],
        rows: [['0.72', '0.28', '0.06'], ['0.92', '0.70', '0.38']], lead: (i) => ['linear', 'cosine'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_SCHEDULE, 'python', 'noise_schedules.py'), output(OUT_SCHEDULE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Training',
    title: 'Training: guess the noise, score with squared error',
    kind: 'Step',
    body: [
      'Training is short to write. Pick a clean example x<sub>0</sub>, a random step t and fresh noise ε. Jump to x<sub>t</sub> with the one-jump formula. Ask the network to guess ε from x<sub>t</sub> and t. The loss is <strong>squared error</strong> between the true and the guessed noise.',
      'This simple loss (Ho et al., 2020) is a reweighted version of a variational bound on the data likelihood, and it trains far more stably than a GAN: there is no second network to fight. One network serves every step, so t is fed in as a set of sine and cosine features, like position in a transformer.',
      'Sampling runs the steps backwards: from pure noise, guess the noise, remove part of it, add a little fresh noise, repeat. The toy model, 141,058 parameters trained in under a minute, put <strong>97.4%</strong> of 5,000 samples on a cluster and covered <strong>all 8</strong>. But it took 1,000 network calls per sample.',
    ],
    example: { title: 'One training step', steps: [
      'x0 from the data, t at random.',
      'Noise ε, then x_t in one jump.',
      'Network guesses ε from x_t and t.',
      'Loss: squared error, then backprop.',
    ] },
    note: { title: 'In AI', text: 'Diffusion training is stable, but slow to converge: image models train for hundreds of thousands of steps, and an exponential moving average (EMA) of the weights is kept and used for sampling because it gives cleaner results.' },
    plain: [
      { term: 'denoiser', means: 'The network that guesses the noise in a noisy input.', everyday: 'A restorer cleaning an old painting.', ai: 'ε_θ(x_t, t).' },
      { term: 'timestep embedding', means: 'Turning the step number into features the network can use.', everyday: 'Telling the restorer how dirty the painting is.', ai: 'Sinusoidal, like positional encodings.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Loss', value: 'squared error on noise' },
      { label: 'On a cluster', value: '97.4%', hot: true },
      { label: 'Clusters', value: '8 of 8' },
      { label: 'Calls per sample', value: '1,000' },
    ],
    view: () => row(
      table({ title: 'DDPM, 1,000 steps', cols: ['result'],
        rows: [['97.4%'], ['8 / 8'], ['0.030'], ['9.9 s']], lead: (i) => ['on a cluster', 'clusters', 'distance', '5,000 samples'][i], rowTone: (i) => (i === 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_TRAIN, 'python', 'train_and_sample.py'), output(OUT_TRAIN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Targets',
    title: 'Predict the noise, the clean data, or v',
    kind: 'Step',
    body: [
      'The network does not have to predict the noise. Given x<sub>t</sub>, knowing the noise tells you the clean data and the other way round, so it can predict <strong>ε</strong> (DDPM), <strong>x<sub>0</sub></strong>, or <strong>v</strong> = √ᾱ · ε − √(1 − ᾱ) · x<sub>0</sub>, a mix that stays well scaled at every noise level.',
      'With the same budget, all four models reached 97–98% on a cluster at 1,000 steps. The difference shows in the details: x<sub>0</sub>-prediction was blurrier (distance <strong>0.077</strong> against 0.030 for ε and 0.029 for v), because guessing the clean point from heavy noise averages the possible answers. The cosine schedule gave the best distance, 0.025.',
      'The choice matters most at the ends of the schedule and for few-step sampling. Stable Diffusion 1.x predicts ε; SD 2 and many video and distilled models predict v; flow models (step 6) predict a velocity, which is close to v.',
    ],
    example: { title: 'Converting between targets', steps: [
      'From ε: x0 = (x_t − √(1−ᾱ) ε) / √ᾱ.',
      'From x0: ε = (x_t − √ᾱ x0) / √(1−ᾱ).',
      'From v: x0 = √ᾱ x_t − √(1−ᾱ) v.',
      'Samplers can use any of them.',
    ] },
    note: { title: 'Interview tip', text: 'A strong answer: “They are equivalent reparameterisations; they weight the loss differently across noise levels. v-prediction is well behaved at both ends, which helps with high resolution and few-step sampling.”' },
    plain: [
      { term: 'ε-prediction', means: 'The network outputs the noise.', everyday: 'Describing the fog, not the view.', ai: 'Classic DDPM.' },
      { term: 'v-prediction', means: 'The network outputs a mix of noise and clean data.', everyday: 'Describing which way to walk to clear the fog.', ai: 'Salimans and Ho, 2022.' },
    ],
    lines: part(4),
    facts: [
      { label: 'ε, linear', value: '0.030' },
      { label: 'x0, linear', value: '0.077' },
      { label: 'v, linear', value: '0.029' },
      { label: 'ε, cosine', value: '0.025', hot: true },
    ],
    view: () => row(
      table({ title: '1,000 steps', cols: ['on a cluster', 'distance'],
        rows: [['97.4%', '0.030'], ['98.4%', '0.077'], ['97.7%', '0.029'], ['98.1%', '0.025']], lead: (i) => ['ε, linear', 'x0, linear', 'v, linear', 'ε, cosine'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_TARGET, 'python', 'prediction_targets.py'), output(OUT_TARGET, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Samplers',
    title: 'DDPM and DDIM: fewer steps, and a fixed path',
    kind: 'Step',
    body: [
      'A thousand network calls per sample is slow. The same trained model can <strong>skip steps</strong>: jump from step t straight to a much earlier step s. With 100 steps the samples were as good as with 1,000 (97.5% on a cluster), 10 times faster. Below about 10 steps quality falls apart: 5 steps put only 28–34% on a cluster.',
      '<strong>DDIM</strong> (2020) uses the same network but adds <strong>no fresh noise</strong> during sampling. On quality per step it was not better here: the two were within a few points at every step count. Its real gifts are different. The same start noise always gives the <strong>same sample</strong> (moved 0.0000, against 3.2 for DDPM-style).',
      'And the path can be run <strong>backwards</strong>: real points sent to noise and back came home with error 0.037, against a cluster spread of 0.15. This <strong>DDIM inversion</strong> is how editing tools find the noise behind a real photo, then re-generate it with a changed prompt. Modern samplers (DPM-Solver, Euler, Heun) treat sampling as solving an equation and need 20–30 steps.',
    ],
    example: { title: 'Picking a sampler', steps: [
      'Default: 20–50 steps, DPM-Solver++ or Euler.',
      'Reproducible: deterministic (DDIM-style).',
      'Editing a real image: DDIM inversion.',
      'Under 10 steps: a distilled model (step 10).',
    ] },
    note: { title: 'In AI', text: 'In Hugging Face diffusers, the sampler is called a scheduler and can be swapped on a trained pipeline, for example pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config).' },
    plain: [
      { term: 'DDIM', means: 'A sampler with no fresh noise, so the same start gives the same result.', everyday: 'A fixed hiking route instead of wandering.', ai: 'eta = 0.' },
      { term: 'inversion', means: 'Running the sampler backwards to find the noise behind an image.', everyday: 'Retracing your steps to where you started.', ai: 'Basis of many editing methods.' },
    ],
    lines: part(5),
    facts: [
      { label: '100 steps', value: '97.5% (as good as 1,000)' },
      { label: '5 steps', value: '28–34%' },
      { label: 'Same noise twice', value: 'DDIM 0.0000 apart', hot: true },
      { label: 'Inversion error', value: '0.037' },
    ],
    view: () => row(
      table({ title: 'on a cluster', cols: ['DDPM-style', 'DDIM'],
        rows: [['97.4%', '95.9%'], ['97.5%', '95.3%'], ['91.8%', '91.2%'], ['79.4%', '82.5%'], ['28.1%', '34.0%']], lead: (i) => ['1,000 steps', '100 steps', '20 steps', '10 steps', '5 steps'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_SAMPLER, 'python', 'samplers.py'), output(OUT_SAMPLER, { title: 'Output', tone: (i) => (i === 8 || i === 9 ? 'drop' : i === 10 || i === 11 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Flow',
    title: 'Flow matching: a straight line from data to noise',
    kind: 'Step',
    body: [
      '<strong>Flow matching</strong> and <strong>rectified flow</strong> (2022) drop the schedule maths. Draw a straight line between a data point (t = 0) and a noise sample (t = 1): x<sub>t</sub> = (1 − t) · x<sub>0</sub> + t · z. Train the network to predict the <strong>velocity</strong> along it, z − x<sub>0</sub>. Sampling walks from noise back to data with plain Euler steps.',
      'With the same network and budget, flow beat DDIM at every step count, and the gap grows as steps shrink: at 10 steps 93.4% on a cluster against 82.5%; at <strong>4 steps 80.3% against 13.6%</strong>. Stable Diffusion 3 and Flux are trained this way.',
      'The learned paths are still bent: on average 1.86 times longer than a straight line, because each noise point is pulled toward one of 8 clusters. That bend is why 2 steps still failed (18.3%). <strong>Reflow</strong> trains again on the model’s own noise-to-sample pairs to straighten the paths, which is one route to one-step models.',
    ],
    example: { title: 'Flow matching in four lines', steps: [
      'x0 from data, z noise, t in [0, 1].',
      'x_t = (1 − t) x0 + t z.',
      'Loss: ‖model(x_t, t) − (z − x0)‖².',
      'Sample: x ← x − dt · model(x, t).',
    ] },
    note: { title: 'Interview tip', text: 'Say how it relates: flow matching is diffusion with a different noise path and target. Straight-line paths need fewer steps, and the training code is simpler.' },
    plain: [
      { term: 'velocity field', means: 'For every point and time, which way and how fast to move.', everyday: 'Wind arrows on a weather map.', ai: 'What a flow model predicts.' },
      { term: 'Euler step', means: 'Move a small amount in the current direction, then look again.', everyday: 'Walking by compass, checking every few steps.', ai: 'The simplest ODE solver.' },
    ],
    lines: part(6),
    facts: [
      { label: '10 steps', value: 'flow 93.4%, DDIM 82.5%' },
      { label: '4 steps', value: 'flow 80.3%, DDIM 13.6%', hot: true },
      { label: '2 steps', value: 'flow 18.3%' },
      { label: 'Path bend', value: '1.86× a straight line' },
    ],
    view: () => row(
      table({ title: 'on a cluster', cols: ['flow', 'DDIM'],
        rows: [['97.2%', '95.3%'], ['95.8%', '91.2%'], ['93.4%', '82.5%'], ['80.3%', '13.6%'], ['18.3%', '10.1%']], lead: (i) => ['100 steps', '20 steps', '10 steps', '4 steps', '2 steps'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 4 ? 'drop' : '') }),
      col(codeBox(PY_FLOW, 'python', 'flow_matching.py'), output(OUT_FLOW, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Guidance',
    title: 'Classifier-free guidance: how the prompt steers the picture',
    kind: 'Step',
    body: [
      'To generate on request, the denoiser also receives a <strong>condition</strong>: a class here, a text embedding in Stable Diffusion. <strong>Classifier-free guidance</strong> (Ho and Salimans, 2022) trains one model that sometimes sees the condition and sometimes not (here 10% of labels hidden). At sampling, push away from the unconditioned guess: out = out<sub>uncond</sub> + w · (out<sub>cond</sub> − out<sub>uncond</sub>).',
      'w = 0 ignores the request: the asked cluster came out <strong>13.2%</strong> of the time, chance for 8. w = 1 and 2 hit it <strong>100%</strong>, with a spread close to real data (median 0.160 and 0.151 against 0.177). w = 4 began to push points off the cluster (0.319), and w = 8 overshot badly (2.266).',
      'Images show the same trade: higher w follows the prompt more closely but looks over-saturated and less varied, which is why Stable Diffusion defaults sit around 5–8 and distilled models use 1–2. A <strong>negative prompt</strong> replaces the unconditioned guess, so the model is pushed away from it. Guidance doubles the network calls per step.',
    ],
    example: { title: 'Guidance scale in practice', steps: [
      'w = 1: no extra push.',
      'w ≈ 5–8: typical for text-to-image.',
      'Too high: burnt colours, same-looking images.',
      'Negative prompt: what to move away from.',
    ] },
    note: { title: 'In AI', text: 'In diffusers this is guidance_scale and negative_prompt. Some models fold guidance into the network during distillation, so they need only one call per step and take guidance_scale 0 or 1.' },
    plain: [
      { term: 'conditioning', means: 'Extra input that says what to generate.', everyday: 'An order slip given to a cook.', ai: 'Text embeddings through cross-attention.' },
      { term: 'guidance scale', means: 'How hard sampling is pushed toward the condition.', everyday: 'How strictly a cook follows the slip.', ai: 'w, or CFG scale.' },
    ],
    lines: part(7),
    facts: [
      { label: 'w = 0', value: '13.2% (chance)' },
      { label: 'w = 1 or 2', value: '100%, real spread', hot: true },
      { label: 'w = 8', value: 'overshoots, 2.266' },
      { label: 'Cost', value: '2 calls per step' },
    ],
    view: () => row(
      table({ title: '5,000 requested samples', cols: ['asked cluster', 'spread'],
        rows: [['13.2%', '2.846'], ['100%', '0.160'], ['100%', '0.151'], ['100%', '0.319'], ['100%', '2.266']], lead: (i) => ['w = 0', 'w = 1', 'w = 2', 'w = 4', 'w = 8'][i], rowTone: (i) => (i === 0 || i === 4 ? 'drop' : i === 1 || i === 2 ? 'keep' : '') }),
      col(codeBox(PY_CFG, 'python', 'guidance.py'), output(OUT_CFG, { title: 'Output', tone: (i) => (i === 1 || i === 5 ? 'drop' : i === 2 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Denoiser',
    title: 'The denoiser: told the step, built as a U-Net or a transformer',
    kind: 'Step',
    body: [
      'The denoiser must know how noisy its input is. At step 50 a point is almost clean and needs a nudge; at step 950 it is almost noise and the network must guess the whole thing. The same model trained without t put <strong>85.2%</strong> on a cluster against <strong>95.3%</strong> with t, at 100 DDIM steps.',
      'Real image denoisers are big. A <strong>U-Net</strong> (Stable Diffusion 1.5, SDXL) shrinks the image through convolution blocks and grows it back, with skip connections and attention layers; text enters through <strong>cross-attention</strong>, and t is added in every block. SD 1.5’s U-Net has about <strong>860 million</strong> parameters; the toy one has 141,058.',
      'A <strong>Diffusion Transformer (DiT)</strong> cuts the latent into patches and runs a transformer over them, with t and the prompt fed in through adaptive layer norm or joint attention. It scales more predictably with size, which is why Stable Diffusion 3, Flux and Sora use it.',
    ],
    example: { title: 'Inside a text-to-image denoiser', steps: [
      'Inputs: noisy latent, step t, text embedding.',
      't → sinusoidal features → every block.',
      'Text → cross-attention or joint attention.',
      'Output: noise, v or velocity, same shape.',
    ] },
    note: { title: 'Interview tip', text: 'Know both: “A U-Net is a convolutional encoder-decoder with skip connections; DiT is a vision transformer over latent patches. DiT replaced the U-Net in recent large models because it scales better.”' },
    plain: [
      { term: 'U-Net', means: 'A network that shrinks an image, then grows it back, joining matching sizes.', everyday: 'Zooming out to see the layout, then in to fix detail.', ai: 'SD 1.5, SDXL.' },
      { term: 'cross-attention', means: 'Image features looking up the parts of the prompt that matter to them.', everyday: 'Checking the order slip while cooking each part.', ai: 'How text steers a U-Net.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Told t', value: '95.3% on a cluster', hot: true },
      { label: 'Not told t', value: '85.2%' },
      { label: 'Toy denoiser', value: '141,058 parameters' },
      { label: 'SD 1.5 U-Net', value: 'about 860 million' },
    ],
    view: () => row(
      table({ title: '100 DDIM steps', cols: ['on a cluster', 'distance'],
        rows: [['95.3%', '0.053'], ['85.2%', '0.118']], lead: (i) => ['told t', 'not told t'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_DENOISER, 'python', 'denoiser.py'), output(OUT_DENOISER, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Latent',
    title: 'Latent diffusion: denoise a small code, not the pixels',
    kind: 'Step',
    body: [
      'Most of an image’s numbers are fine detail that a decoder can restore. <strong>Latent diffusion</strong> (Rombach et al., 2022, the paper behind Stable Diffusion) first trains an <strong>autoencoder</strong>, then runs diffusion in its small latent, and decodes at the end. A 512 × 512 image has 786,432 numbers; its 64 × 64 × 4 latent has 16,384, <strong>48× fewer</strong>.',
      'Toy version: the 2-D ring hidden inside 64 numbers. PCA, standing in for the autoencoder, keeps 99.4% of the variance in 2 numbers. With the same 6,000 training steps, diffusing all 64 numbers put only <strong>15.5%</strong> on a cluster; diffusing the 2-number latent and decoding put <strong>92.7%</strong>.',
      'The latent also sets the ceiling: anything the decoder cannot rebuild, such as tiny text or fine faces, the diffusion model cannot make. That is why newer models use latents with more channels (16 in SD 3 and Flux). Video models use the same idea with a latent that also shrinks time.',
    ],
    example: { title: 'Stable Diffusion end to end', steps: [
      'Text encoder turns the prompt into vectors.',
      'Start from noise in the latent space.',
      'Denoiser + guidance, 20–50 steps.',
      'VAE decoder turns the latent into pixels.',
    ] },
    note: { title: 'In AI', text: 'The VAE in a Stable Diffusion pipeline is a separate model: pipe.vae.encode() for img2img and inpainting, pipe.vae.decode() at the end. Swapping in a better VAE can sharpen faces and text without retraining the denoiser.' },
    plain: [
      { term: 'latent', means: 'A small code that stands for a bigger input.', everyday: 'A ZIP file of a photo.', ai: '64 × 64 × 4 for a 512 image.' },
      { term: 'VAE', means: 'A variational autoencoder: an encoder and decoder with a smooth latent.', everyday: 'A packer and unpacker that agree on a format.', ai: 'The image compressor in SD.' },
    ],
    lines: part(9),
    facts: [
      { label: 'PCA keeps', value: '99.4% in 2 of 64' },
      { label: 'Diffuse 64 numbers', value: '15.5% on a cluster' },
      { label: 'Diffuse the latent', value: '92.7%', hot: true },
      { label: '512² image vs latent', value: '48× fewer numbers' },
    ],
    view: () => row(
      table({ title: 'same 6,000 training steps', cols: ['on a cluster', 'distance'],
        rows: [['15.5%', '0.373'], ['92.7%', '0.030']], lead: (i) => ['64 raw numbers', '2-number latent'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_LATENT, 'python', 'latent_diffusion.py'), output(OUT_LATENT, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Distill',
    title: 'Distillation: from 50 steps to one',
    kind: 'Step',
    body: [
      'Even 20–50 steps are slow for a live app. <strong>Distillation</strong> trains a fast student from a slow teacher. The simplest form: run the teacher’s deterministic path from many noise samples, record where each ends, and teach a student to jump there in <strong>one step</strong>.',
      'The teacher at 50 steps put 94.4% on a cluster; forced into 1 step it put <strong>9.7%</strong>. The student, trained on 40,000 teacher pairs in about half a minute, put <strong>92.5%</strong> on a cluster in one call. A careful version of this is how real products reach 1–4 steps.',
      'Named methods: <strong>progressive distillation</strong> halves the steps again and again; <strong>consistency models</strong> and <strong>LCM</strong> teach every point on a path to map to its end; <strong>adversarial distillation</strong> (SDXL-Turbo, SD3-Turbo) adds a GAN-style critic for sharpness. The cost is some quality and less variety, and guidance is usually baked in.',
    ],
    example: { title: 'Ways to speed up sampling', steps: [
      'Better solver: 1,000 → 20–30 steps.',
      'Flow matching: straighter paths.',
      'Distillation: 1–4 steps.',
      'Latent space and smaller models: cheaper steps.',
    ] },
    note: { title: 'In AI', text: 'Distilled checkpoints such as SDXL-Turbo, LCM-LoRA or Flux schnell are used with num_inference_steps between 1 and 4 and little or no guidance; using them with 50 steps and high guidance makes worse images, not better.' },
    plain: [
      { term: 'distillation', means: 'Training a small or fast model to copy a slow one.', everyday: 'An apprentice learning shortcuts from a master.', ai: 'Teacher → student.' },
      { term: 'consistency model', means: 'A model that maps any point on a path straight to its end.', everyday: 'Knowing the destination from anywhere on the route.', ai: 'LCM, sCM.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Teacher, 50 steps', value: '94.4%' },
      { label: 'Teacher, 1 step', value: '9.7%' },
      { label: 'Student, 1 step', value: '92.5%', hot: true },
      { label: 'Training data', value: '40,000 teacher pairs' },
    ],
    view: () => row(
      col(
        table({ title: '5,000 samples', cols: ['on a cluster', 'distance'],
          rows: [['94.4%', '0.054'], ['9.7%', '0.879'], ['92.5%', '0.055']], lead: (i) => ['teacher, 50 steps', 'teacher, 1 step', 'student, 1 step'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
        callout('Diffusion learns to remove noise. Train with squared error on a random step; sample from noise with a good solver; steer with classifier-free guidance; work in a latent; and distil or use flow matching when you need speed.', 'hot'),
      ),
      col(codeBox(PY_DISTILL, 'python', 'distillation.py'), output(OUT_DISTILL, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about diffusion models',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 6 and 8 come up most: the forward and reverse process, the one-jump formula, DDPM versus DDIM, and classifier-free guidance. Be ready to write the training loop in five lines and the guidance formula from memory.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: which model and sampler you would run, how many steps and what guidance scale, when a distilled model is worth the quality loss, how you would serve it on a GPU with batching, and how you would label generated images.' },
    view: () => row(col(...DIF_QA.slice(0, 5)), col(...DIF_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is the noise schedule; 2 is the one-jump formula; 3 is guidance; 4 is sampling cost; 5 is latent size.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take the 2-D toy further: train on MNIST digits (28 × 28) with a small U-Net, first in pixels, then in the latent of a small autoencoder. Add class labels with classifier-free guidance, compare 50-step DDIM with 10-step flow matching, and plot samples at guidance 1, 3 and 7.' },
    lines: part(11),
    view: () => row(
      col(...DIF_PRACTICE_CARDS),
      col(
        codeBox(DIF_PY_PRACTICE, 'python', 'practice.py'),
        output(DIF_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
