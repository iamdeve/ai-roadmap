// 09 · Video Generation: how models make moving pictures, each idea run for
// real on small clips. Video as numbers, why frame-by-frame generation fails,
// compressing space and time together (video autoencoders), next-frame
// prediction and drift, latent video diffusion over whole clips, text- and
// image-to-video conditioning, space-time transformers and their attention
// cost, FVD-style evaluation, longer videos by chunks, and frame
// interpolation and cascades. 09 Image Generation covers the generator
// families; 09 Diffusion Models goes deeper into diffusion itself.
//
// Every output below was printed by Python 3.13 with PyTorch 2.15.0, NumPy
// 2.5 and SciPy 1.18 on a 4-core CPU (run, not typed). The clips are made in
// code: a soft ball moving and bouncing on a 12 x 12 frame for 8 frames, so
// nothing is downloaded and every model trains in minutes. The diffusion
// steps use a latent the toy data gives for free (the ball's position);
// real models learn their latent with a video autoencoder. Timings vary by
// run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_VIDEO = String.raw`# A video is a stack of images over time: frames x height x width x colour channels.
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
for name, (sec, fps, h, w) in (('5 s clip, 720p, 24 fps', (5, 24, 720, 1280)), ('5 s clip, 1080p, 30 fps', (5, 30, 1080, 1920)),
                               ('one 1080p image', (1, 1, 1080, 1920))):
    n = sec * fps * h * w * 3
    print(f'{name:<24} {sec * fps:>3} frame{"s" if sec * fps > 1 else " "} x {h} x {w} x 3 = {n:>13,} numbers')
# A toy data set made in code: a soft ball moving in a straight line on a 12 x 12 frame, bouncing off
# the walls, 8 frames per clip. Fresh random clips can be drawn at any time, so nothing is downloaded.
S, T = 12, 8
yy, xx = torch.meshgrid(torch.arange(S, dtype=torch.float32), torch.arange(S, dtype=torch.float32), indexing='ij')
def render(px, py): return torch.exp(-((xx - px[..., None, None]) ** 2 + (yy - py[..., None, None]) ** 2) / 2.0)
def bounce(p):                                   # reflect positions into the frame, 1 to S-2
    lo, hi = 1.0, S - 2.0; span = hi - lo; q = (p - lo) % (2 * span); return lo + torch.where(q > span, 2 * span - q, q)
def clips(n, g=None, direction=None, frames=T):
    p0 = torch.rand(n, 2, generator=g) * (S - 3) + 1
    ang = torch.rand(n, generator=g) * 2 * math.pi if direction is None else direction * math.pi / 2 + (torch.rand(n, generator=g) - 0.5) * 0.6
    v = torch.stack([ang.cos(), ang.sin()], 1) * (0.8 + 0.6 * torch.rand(n, 1, generator=g))
    path = bounce(p0[:, None] + torch.arange(frames, dtype=torch.float32)[None, :, None] * v[:, None])   # (n, T, 2)
    return render(path[..., 0], path[..., 1]), path                                                 # (n, T, S, S)
def where(frames):                               # where is the ball? brightness-weighted centre
    w_ = frames.clamp(min=0) ** 2; tot = w_.sum((-1, -2)) + 1e-8
    return torch.stack([(w_ * xx).sum((-1, -2)) / tot, (w_ * yy).sum((-1, -2)) / tot], -1)
def motion(video):                               # step size per frame, and how far from a straight steady path
    p = where(video); step = (p[:, 1:] - p[:, :-1]).norm(dim=-1)
    bend = (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]).norm(dim=-1)
    return step.mean().item(), bend.median().item()
def ball_shape(video):                           # how much each frame looks like one clean ball (1 = perfect)
    p = where(video); ref = render(p[..., 0], p[..., 1])
    a, b = video.flatten(-2), ref.flatten(-2)
    return F.cosine_similarity(a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True), -1).mean().item()
g = torch.Generator().manual_seed(1); real, path = clips(2000, g)
print(f'toy clip: {T} frames x {S} x {S} = {T * S * S:,} numbers')
print(f'real clips: ball moves {motion(real)[0]:.2f} px per frame, path bend {motion(real)[1]:.2f} px, ball shape {ball_shape(real):.3f}')
d_next = (real[:, 1:] - real[:, :-1]).abs().mean().item(); d_rand = (real[:, 1:] - real[torch.randperm(2000), :-1]).abs().mean().item()
print(f'pixel change frame to next frame {d_next:.4f}; to a frame of another clip {d_rand:.4f}: neighbouring frames are much alike')`;
const OUT_VIDEO = String.raw`5 s clip, 720p, 24 fps   120 frames x 720 x 1280 x 3 =   331,776,000 numbers
5 s clip, 1080p, 30 fps  150 frames x 1080 x 1920 x 3 =   933,120,000 numbers
one 1080p image            1 frame  x 1080 x 1920 x 3 =     6,220,800 numbers
toy clip: 8 frames x 12 x 12 = 1,152 numbers
real clips: ball moves 1.04 px per frame, path bend 0.00 px, ball shape 1.000
pixel change frame to next frame 0.0341; to a frame of another clip 0.0765: neighbouring frames are much alike`;
const PY_ONEBYONE = String.raw`# The naive way: use a perfect image generator for each frame on its own. Here each frame is a real
# frame, taken from a different random clip at the same time step. Every frame looks right; the video does not.
indep = real[torch.stack([torch.randperm(2000) for _ in range(T)], 1), torch.arange(T)]
for name, v in (('real clips', real), ('frames made one by one', indep)):
    step, bend = motion(v)
    print(f'{name:<23} ball shape {ball_shape(v):.3f}, moves {step:.2f} px per frame, path bend {bend:.2f} px')
print('a video model must make frames that agree with each other: the same object, moving smoothly')`;
const OUT_ONEBYONE = String.raw`real clips              ball shape 1.000, moves 1.04 px per frame, path bend 0.00 px
frames made one by one  ball shape 1.000, moves 4.70 px per frame, path bend 8.02 px
a video model must make frames that agree with each other: the same object, moving smoothly`;
const PY_COMPRESS = String.raw`# Video models compress first. Neighbouring frames repeat most of their content, so compressing
# space and time together beats compressing each frame alone. Same budget of numbers per clip:
X = real.reshape(2000, -1); Xf = real.reshape(2000 * T, -1)
def pca_err(data, k, test):                      # keep the top k directions of the data, measure rebuild error
    mu = data.mean(0); _, _, V = torch.linalg.svd(data[:1500 * (data.shape[0] // 2000)] - mu, full_matrices=False)
    z = (test - mu) @ V[:k].T; return ((z @ V[:k] + mu - test) ** 2).mean().item()
for per_clip in (16, 48, 96):
    e_frame = pca_err(Xf, per_clip // T, Xf[1500 * T:]); e_clip = pca_err(X, per_clip, X[1500:])
    print(f'{per_clip:>3} numbers per clip: frame by frame ({per_clip // T} per frame) error {e_frame:.4f}; '
          f'space and time together {e_clip:.4f}')
# A video autoencoder learns a small latent. Here the perfect latent is known: the ball's x, y per frame.
lat = path.reshape(2000, -1)                     # (clips, 16): 8 frames x 2 numbers
back = render(path[..., 0], path[..., 1])
print(f'latent = ball position: {lat.shape[1]} numbers per clip instead of {T * S * S:,} ({T * S * S // lat.shape[1]}x fewer), '
      f'rebuild error {((back - real) ** 2).mean():.4f}')
for name, (f, h, w, tc, sc, ch) in (('5 s 720p, 24 fps, a typical video VAE', (120, 720, 1280, 4, 8, 16)),):
    lt = (f // tc + 1) * (h // sc) * (w // sc) * ch
    print(f'{name}: {f * h * w * 3:,} numbers -> latent {f // tc + 1} x {h // sc} x {w // sc} x {ch} = {lt:,} ({f * h * w * 3 / lt:.0f}x fewer)')`;
const OUT_COMPRESS = String.raw` 16 numbers per clip: frame by frame (2 per frame) error 0.0148; space and time together 0.0092
 48 numbers per clip: frame by frame (6 per frame) error 0.0090; space and time together 0.0042
 96 numbers per clip: frame by frame (12 per frame) error 0.0044; space and time together 0.0018
latent = ball position: 16 numbers per clip instead of 1,152 (72x fewer), rebuild error 0.0000
5 s 720p, 24 fps, a typical video VAE: 331,776,000 numbers -> latent 31 x 90 x 160 x 16 = 7,142,400 (46x fewer)`;
const PY_NEXT = String.raw`# Autoregressive video: predict the next frame from the last two, then feed predictions back in.
nextf = nn.Sequential(nn.Linear(2 * S * S, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, S * S))
opt = torch.optim.Adam(nextf.parameters(), 1e-3); g = torch.Generator().manual_seed(2)
for step in range(4000):
    v = clips(256, g)[0]; i = torch.randint(0, T - 2, (256,))
    ctx = torch.cat([v[torch.arange(256), i], v[torch.arange(256), i + 1]], 1).flatten(1)
    loss = F.mse_loss(nextf(ctx), v[torch.arange(256), i + 2].flatten(1)); opt.zero_grad(); loss.backward(); opt.step()
long, lpath = clips(500, torch.Generator().manual_seed(3), frames=24)
with torch.no_grad():
    one = F.mse_loss(nextf(long[:, :2].flatten(1)), long[:, 2].flatten(1)).item()
    out = [long[:, 0], long[:, 1]]
    for k in range(22): out.append(nextf(torch.cat([out[-2], out[-1]], 1).flatten(1)).view(-1, S, S).clamp(0, 1))
roll = torch.stack(out, 1)
print(f'one step ahead from real frames: error {one:.4f}')
for k in (2, 4, 8, 16, 23):
    pe = (where(roll[:, k]) - lpath[:, k]).norm(dim=-1).mean()
    print(f'frame {k + 1:>2} from its own predictions: position off by {pe:.2f} px, ball shape {ball_shape(roll[:, k:k + 1]):.3f}, '
          f'brightest pixel {roll[:, k].amax((-1, -2)).mean():.2f} (real {long[:, k].amax((-1, -2)).mean():.2f})')`;
const OUT_NEXT = String.raw`one step ahead from real frames: error 0.0003
frame  3 from its own predictions: position off by 0.09 px, ball shape 0.999, brightest pixel 0.91 (real 0.92)
frame  5 from its own predictions: position off by 0.37 px, ball shape 0.998, brightest pixel 0.86 (real 0.92)
frame  9 from its own predictions: position off by 1.36 px, ball shape 0.994, brightest pixel 0.83 (real 0.92)
frame 17 from its own predictions: position off by 2.79 px, ball shape 0.993, brightest pixel 0.81 (real 0.92)
frame 24 from its own predictions: position off by 3.73 px, ball shape 0.991, brightest pixel 0.80 (real 0.92)`;
const PY_DIFF = String.raw`# Latent video diffusion (the idea behind Sora, Veo, Wan and others): diffuse in the small latent,
# all frames at once, then decode. Latent here: the ball's x, y for 8 frames, scaled to about -1..1.
NT = 100; betas = torch.linspace(1e-4, 0.1, NT); abar = torch.cumprod(1 - betas, 0)
def enc(p): return (p.reshape(len(p), -1) - S / 2 + 0.5) / 4
def dec(z, frames=T): p = (z * 4 + S / 2 - 0.5).reshape(len(z), frames, 2); return render(p[..., 0], p[..., 1])
class Den(nn.Module):                            # sees a noisy latent, the step t and a label (4 = none)
    def __init__(self, dim, width=512):
        super().__init__(); self.lab = nn.Embedding(5, 32)
        self.net = nn.Sequential(nn.Linear(dim + 64, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))
    def forward(self, x, t, lab):
        f = torch.exp(-math.log(1000) * torch.arange(16) / 16) * t[:, None]
        return self.net(torch.cat([x, torch.sin(f), torch.cos(f), self.lab(lab)], 1))
def train_den(dim, make, steps=8000, seed=4):
    torch.manual_seed(seed); m = Den(dim); opt = torch.optim.Adam(m.parameters(), 1e-3); g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        x0, lab = make(g); t = torch.randint(NT, (len(x0),)); eps = torch.randn_like(x0)
        xt = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps
        lab = torch.where(torch.rand(len(x0)) < 0.1, 4, lab)                  # 10% of the time, no label
        loss = F.mse_loss(m(xt, t.float(), lab), eps); opt.zero_grad(); loss.backward(); opt.step()
    return m
def make_clip(g):
    lab = torch.randint(4, (256,), generator=g); return enc(clips(256, g, lab.float())[1]), lab
def make_frame(g):                               # one frame's position only, from a random clip and time
    lab = torch.randint(4, (256,), generator=g); p = clips(256, g, lab.float())[1]
    return enc(p[torch.arange(256), torch.randint(T, (256,), generator=g)][:, None]), lab
def sample(m, n, dim, lab=None, w=1.0, keep=None, seed=0):   # keep = (mask, known latent): fixed parts
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, dim, generator=g)
    lab = torch.full((n,), 4) if lab is None else lab; none = torch.full((n,), 4)
    with torch.no_grad():
        for t in range(NT - 1, -1, -1):
            tt = torch.full((n,), float(t)); eps = m(x, tt, lab)
            if w != 1.0: e0 = m(x, tt, none); eps = e0 + w * (eps - e0)          # classifier-free guidance
            x0 = ((x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()).clamp(-1.6, 1.6)
            if t == 0: x = x0; break
            ab1 = abar[t - 1]
            x = (ab1.sqrt() * betas[t] * x0 + (1 - betas[t]).sqrt() * (1 - ab1) * x) / (1 - abar[t])
            x = x + ((1 - ab1) / (1 - abar[t]) * betas[t]).sqrt() * torch.randn(n, dim, generator=g)
            if keep is not None:
                mk, xk = keep; x = mk * (ab1.sqrt() * xk + (1 - ab1).sqrt() * torch.randn(n, dim, generator=g)) + (1 - mk) * x
    if keep is not None: x = keep[0] * keep[1] + (1 - keep[0]) * x
    return x
t0 = time.time(); clip_den = train_den(T * 2, make_clip); frame_den = train_den(2, make_frame); print(f'trained both in {time.time() - t0:.0f} s')
t0 = time.time(); v_clip = dec(sample(clip_den, 500, T * 2)); t_clip = time.time() - t0
v_frame = dec(torch.cat([sample(frame_den, 500, 2, seed=k) for k in range(T)], 1))
for name, v in (('real clips', real[:500]), ('diffuse each frame alone', v_frame), ('diffuse the whole clip', v_clip)):
    step, bend = motion(v); print(f'{name:<25} moves {step:.2f} px per frame, path bend {bend:.2f} px, ball shape {ball_shape(v):.3f}')
print(f'500 clips: {NT} passes, {t_clip:.2f} s')`;
const OUT_DIFF = String.raw`trained both in 99 s
real clips                moves 1.05 px per frame, path bend 0.00 px, ball shape 1.000
diffuse each frame alone  moves 4.67 px per frame, path bend 8.05 px, ball shape 1.000
diffuse the whole clip    moves 0.91 px per frame, path bend 0.42 px, ball shape 1.000
500 clips: 100 passes, 0.24 s`;
const PY_COND = String.raw`# Conditioning. Text-to-video: the clip model also learned a label (right, down, left, up), standing in
# for a text prompt. Classifier-free guidance pushes harder toward the label (09 Image Generation).
want = torch.arange(4).repeat_interleave(100)
def heading(z):                                  # which way the ball starts: 0 right, 1 down, 2 left, 3 up
    p = (z * 4).reshape(len(z), T, 2); d = p[:, 1] - p[:, 0]
    return (torch.round(torch.atan2(d[:, 1], d[:, 0]) / (math.pi / 2)) % 4).long()
for w in (0.0, 1.0, 3.0):
    z = sample(clip_den, 400, T * 2, lab=want, w=w, seed=1); v = dec(z)
    print(f'guidance {w}: moves the asked way {(heading(z) == want).float().mean():.0%}, '
          f'path bend {motion(v)[1]:.2f} px, ball shape {ball_shape(v):.3f}')
# Image-to-video: fix the first frame (here its latent) and let the model fill in the rest, like inpainting.
given = enc(clips(400, torch.Generator().manual_seed(9))[1]); mask = torch.zeros(T * 2); mask[:2] = 1
z = sample(clip_den, 400, T * 2, keep=(mask, given), seed=2); p, pg = (z * 4).reshape(400, T, 2), (given * 4).reshape(400, T, 2)
print(f'image to video: frame 1 off by {(p[:, 0] - pg[:, 0]).norm(dim=-1).mean():.2f} px; '
      f'step frame 1 -> 2 {(p[:, 1] - p[:, 0]).norm(dim=-1).mean():.2f} px, later steps {(p[:, 2:] - p[:, 1:-1]).norm(dim=-1).mean():.2f} px; '
      f'path bend {motion(dec(z))[1]:.2f} px')`;
const OUT_COND = String.raw`guidance 0.0: moves the asked way 23%, path bend 0.43 px, ball shape 1.000
guidance 1.0: moves the asked way 98%, path bend 0.32 px, ball shape 1.000
guidance 3.0: moves the asked way 100%, path bend 0.55 px, ball shape 1.000
image to video: frame 1 off by 0.00 px; step frame 1 -> 2 1.57 px, later steps 0.98 px; path bend 0.50 px`;
const PY_DIT = String.raw`# Inside a real video model: a transformer over space-time patches. Count the tokens, and the cost of
# attention, which grows with the square of the token count.
lat_f, lat_h, lat_w, patch = 31, 90, 160, 2                  # the 5 s 720p latent from step 3, 2 x 2 patches
per_frame = (lat_h // patch) * (lat_w // patch); n = lat_f * per_frame
print(f'tokens: {lat_f} latent frames x {per_frame:,} patches = {n:,} (a long LLM prompt is 100,000)')
full = n * n; fact = lat_f * per_frame ** 2 + per_frame * lat_f ** 2
print(f'attention pairs: full space-time {full:.2e}; space then time (factorised) {fact:.2e}, {full / fact:.0f}x fewer')
for tok in (2048, 4096, 8192):                               # time real attention on this CPU, 64 dims, 1 head
    q = torch.randn(1, 1, tok, 64); t0 = time.perf_counter()
    for _ in range(3): F.scaled_dot_product_attention(q, q, q)
    ms = (time.perf_counter() - t0) / 3 * 1000; print(f'{tok:>5} tokens: attention {ms:6.1f} ms')
print(f'at this speed one full attention over {n:,} tokens would take about {ms / 1000 * (n / 8192) ** 2:.0f} s, per head, per layer, per step')`;
const OUT_DIT = String.raw`tokens: 31 latent frames x 3,600 patches = 111,600 (a long LLM prompt is 100,000)
attention pairs: full space-time 1.25e+10; space then time (factorised) 4.05e+08, 31x fewer
 2048 tokens: attention    4.9 ms
 4096 tokens: attention   11.4 ms
 8192 tokens: attention   46.8 ms
at this speed one full attention over 111,600 tokens would take about 9 s, per head, per layer, per step`;
const PY_EVAL = String.raw`# Evaluation. FVD (Fréchet video distance) is FID for whole clips: embed each clip with a video network,
# compare the two clouds of embeddings. A per-frame score cannot see motion. Here a frame's features are
# its ball position and brightness; a clip's features are the positions over all 8 frames.
def frechet(A, B):
    from scipy.linalg import sqrtm
    A, B = A.double().numpy(), B.double().numpy(); ca, cb = np.cov(A.T) + 1e-6 * np.eye(A.shape[1]), np.cov(B.T) + 1e-6 * np.eye(A.shape[1])
    return float(((A.mean(0) - B.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * sqrtm(ca @ cb).real))
def frame_feats(v): f = v.flatten(0, 1); return torch.cat([where(f), f.amax((-1, -2))[:, None]], 1)
def clip_feats(v): return where(v).flatten(1)
ref = clips(500, torch.Generator().manual_seed(11))[0]
sets = {'real, other clips': real[1000:1500], 'frames made one by one': indep[:500], 'next-frame, frames 1-8': roll[:, :T], 'next-frame, frames 17-24': roll[:, 16:],
        'diffuse each frame alone': v_frame, 'diffuse the whole clip': v_clip}
for name, v in sets.items():
    print(f'{name:<25} per-frame distance {frechet(frame_feats(ref), frame_feats(v)):6.2f}, '
          f'clip distance (FVD-style) {frechet(clip_feats(ref), clip_feats(v)):6.1f}')`;
const OUT_EVAL = String.raw`real, other clips         per-frame distance   0.13, clip distance (FVD-style)    1.6
frames made one by one    per-frame distance   0.04, clip distance (FVD-style)   90.4
next-frame, frames 1-8    per-frame distance   0.02, clip distance (FVD-style)    1.0
next-frame, frames 17-24  per-frame distance   0.29, clip distance (FVD-style)    3.2
diffuse each frame alone  per-frame distance   0.03, clip distance (FVD-style)   88.9
diffuse the whole clip    per-frame distance   0.30, clip distance (FVD-style)    3.2`;
const PY_LONG = String.raw`# Longer videos than the model was trained on: make 8 frames, then make the next 8 with the last 2
# frames fixed (as in image-to-video), keep the 6 new ones, and repeat. Without that link, chunks jump.
def extend(chunks, linked, seed=0):
    z = sample(clip_den, 300, T * 2, seed=seed); frames = [z.reshape(300, T, 2)]
    mask = torch.zeros(T * 2); mask[:4] = 1
    for c in range(1, chunks):
        if linked:
            known = torch.zeros(300, T * 2); known[:, :4] = frames[-1][:, -2:].reshape(300, 4)
            z = sample(clip_den, 300, T * 2, keep=(mask, known), seed=seed + c); frames.append(z.reshape(300, T, 2)[:, 2:])
        else: frames.append(sample(clip_den, 300, T * 2, seed=seed + c).reshape(300, T, 2)[:, 2:])
    return torch.cat(frames, 1) * 4                              # positions in pixels, (300, frames, 2)
for linked in (False, True):
    p = extend(4, linked); steps = (p[:, 1:] - p[:, :-1]).norm(dim=-1)
    seams = [7, 13, 19]                                          # steps that cross from one chunk into the next
    inside = steps[:, [k for k in range(steps.shape[1]) if k not in seams]].mean()
    print(f'{"linked by 2 frames" if linked else "independent chunks"}: {p.shape[1]} frames; step inside a chunk {inside:.2f} px, '
          f'step across a seam {steps[:, seams].mean():.2f} px')`;
const OUT_LONG = String.raw`independent chunks: 26 frames; step inside a chunk 0.92 px, step across a seam 4.56 px
linked by 2 frames: 26 frames; step inside a chunk 0.93 px, step across a seam 1.52 px`;
const PY_CASCADE = String.raw`# Filling in frames between two frames (frame interpolation) is how many systems reach 24-60 fps
# cheaply. Make frame 2 from frames 1 and 3 of 400 held-out clips, three ways.
hv, hp = clips(400, torch.Generator().manual_seed(12))
blend = (hv[:, 0] + hv[:, 2]) / 2                              # cross-fade: average the two frames
mid = (where(hv[:, :1]) + where(hv[:, 2:3])) / 2; moved = render(mid[:, 0, 0], mid[:, 0, 1])   # follow the motion
mask = torch.ones(T * 2); mask[2:4] = 0                         # the clip model fills only frame 2
filled = dec(sample(clip_den, 400, T * 2, keep=(mask, enc(hp)), seed=5))[:, 1]
for name, f in (('real frame 2', hv[:, 1]), ('cross-fade', blend), ('move the ball halfway', moved), ('clip diffusion fills it', filled)):
    err = (where(f[:, None])[:, 0] - hp[:, 1]).norm(dim=-1).mean()
    print(f'{name:<24} position off {err:.2f} px, ball shape {ball_shape(f[:, None]):.3f}, brightest pixel {f.amax((-1, -2)).mean():.2f}')
# The cost of a cascade: make a small, slow clip, then add frames and pixels.
base = 16 * 480 * 848; final = 24 * 720 * 1280
print(f'base 16 fps 480p: {base:,} pixels per second; final 24 fps 720p: {final:,} ({final / base:.1f}x more), '
      f'made by an interpolator and an upscaler instead of the big model')`;
const OUT_CASCADE = String.raw`real frame 2             position off 0.00 px, ball shape 1.000, brightest pixel 0.92
cross-fade               position off 0.12 px, ball shape 0.920, brightest pixel 0.60
move the ball halfway    position off 0.12 px, ball shape 1.000, brightest pixel 0.92
clip diffusion fills it  position off 0.34 px, ball shape 1.000, brightest pixel 0.92
base 16 fps 480p: 6,512,640 pixels per second; final 24 fps 720p: 22,118,400 (3.4x more), made by an interpolator and an upscaler instead of the big model`;
const VID_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. 10 s of 1080p video at 30 fps, RGB, against one 1080p image
img = 1080 * 1920 * 3; vid = 10 * 30 * img
print(f'P1 one frame {img:,} numbers; the video {vid:,} = {vid // img} images')

# P2. a video VAE that keeps the first frame and then shrinks time 4x, space 8x, with 16 channels
f, h, w = 81, 480, 832
lf = (f - 1) // 4 + 1; lat = lf * (h // 8) * (w // 8) * 16
print(f'P2 latent {lf} x {h // 8} x {w // 8} x 16 = {lat:,}; pixels {f * h * w * 3:,}; {f * h * w * 3 / lat:.0f}x fewer')

# P3. 2 x 2 patches over that latent; attention pairs, full vs space then time
per = (h // 8 // 2) * (w // 8 // 2); n = lf * per
print(f'P3 {per:,} patches per latent frame, {n:,} tokens; full {n * n:,} pairs, factorised {lf * per ** 2 + per * lf ** 2:,} ({n * n / (lf * per ** 2 + per * lf ** 2):.0f}x fewer)')

# P4. a 30 s video in chunks of 81 frames at 16 fps, each chunk reusing the last 5 frames of the one before
need = 30 * 16; chunks, have = 1, 81
while have < need: chunks += 1; have += 81 - 5
print(f'P4 {need} frames needed: {chunks} chunks make {have} frames')

# P5. 4 s made at 8 fps, interpolated to 24 fps
made = 4 * 8; total = 4 * 24
print(f'P5 the big model makes {made} frames; the interpolator adds {total - made} ({(total - made) / total:.0%} of the final frames)')`;
const VID_OUT_PRACTICE = String.raw`P1 one frame 6,220,800 numbers; the video 1,866,240,000 = 300 images
P2 latent 21 x 60 x 104 x 16 = 2,096,640; pixels 97,044,480; 46x fewer
P3 1,560 patches per latent frame, 32,760 tokens; full 1,073,217,600 pairs, factorised 51,793,560 (21x fewer)
P4 480 frames needed: 7 chunks make 537 frames
P5 the big model makes 32 frames; the interpolator adds 64 (67% of the final frames)`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['video as numbers', PY_VIDEO],
  ['frames made one by one', PY_ONEBYONE],
  ['compressing space and time', PY_COMPRESS],
  ['next-frame prediction', PY_NEXT],
  ['latent video diffusion', PY_DIFF],
  ['text- and image-to-video', PY_COND],
  ['space-time attention cost', PY_DIT],
  ['evaluating video', PY_EVAL],
  ['longer videos by chunks', PY_LONG],
  ['interpolation and cascades', PY_CASCADE],
  ['practice: solutions', VID_PY_PRACTICE],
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

const VID_QA = [
  card('1. Why is video generation harder than image generation?', 'A video is many images that must agree: the same objects, lighting and smooth, physical motion. It is also huge: 5 s of 720p at 24 fps is 331,776,000 numbers, 53× one 1080p image (step 1). So a model needs a way to keep frames consistent and a way to make the size manageable.'),
  card('2. Why not generate each frame with an image model?', 'Each frame can look perfect while the video is broken. Frames drawn one by one had a perfect ball shape (1.000) but the ball jumped 4.70 px per frame instead of 1.04, with paths bending by 8 px (step 2). Frames must be generated together, or each conditioned on the ones before.'),
  card('3. What does a video autoencoder do, and why compress space and time together?', 'It turns a clip into a much smaller latent and back, so the generator works on fewer numbers. Neighbouring frames repeat most of their content, so compressing them together wins: with 48 numbers per clip, the rebuild error was 0.0042 for space and time together vs 0.0090 frame by frame (step 3). Typical video VAEs shrink time 4× and each side 8×, about 46× fewer numbers.'),
  card('4. What goes wrong with next-frame prediction?', 'Each predicted frame becomes the input for the next, so errors build up. One step ahead the error was tiny (0.0003), but after 24 frames the ball was 3.73 px off and fading (brightest pixel 0.80 vs 0.92 for real frames, step 4). A model trained with squared error also averages the possible futures, which shows up as blur. Autoregressive video models add noise, tokens or diffusion per frame to fight this.'),
  card('5. How does latent video diffusion work?', 'Encode clips into a latent, add noise to the whole clip, and train a network to predict the noise; to generate, denoise a random latent over many steps and decode it. Because all frames are denoised together, motion stays smooth: 0.91 px per frame with a path bend of 0.42 px, against 4.67 px and 8.05 px when each frame was diffused alone (step 5). Sora, Veo, Wan and HunyuanVideo follow this pattern.'),
  card('6. How are text-to-video and image-to-video done?', 'Text: the denoiser receives a text embedding, and classifier-free guidance pushes toward it; here guidance 0, 1 and 3 moved the ball the asked way 23%, 98% and 100% of the time (step 6). Image: the first frame is given and the model fills in the rest. Simply replacing frame 1 worked but left a jolt (1.57 px vs 0.98 px steps), so real models are trained with the first frame as an extra input.'),
  card('7. What architecture do large video models use, and what limits it?', 'A diffusion transformer over space-time patches of the latent. 5 s of 720p gives about 111,600 tokens, and attention cost grows with the square: 1.25 × 10¹⁰ pairs for full attention. Factorised attention (within each frame, then across time at each place) needs 31× fewer (step 7). Long clips, high resolution and GPU memory set the limits.'),
  card('8. How do you evaluate a video generator?', 'FVD (Fréchet video distance) compares embeddings of whole clips, so it sees motion; per-frame FID does not. Frames made one by one scored 0.04 per frame (looks perfect) but 90.4 on the clip distance, against 1.6 for real clips (step 8). Add human ratings, prompt match (a CLIP-style score), and checks on motion, physics and identity across frames.'),
  card('9. How do models make videos longer than they were trained on?', 'Generate in chunks and condition each new chunk on the last frames of the one before (sliding window), or make keyframes first and fill between them. Linking chunks by 2 frames cut the jump at each seam from 4.56 px to 1.52 px; inside a chunk steps were 0.93 px (step 9). Drift in identity and scene still builds up over minutes.'),
  card('10. How do production systems keep video generation affordable?', 'Cascades: a big model makes a short, low-frame-rate, low-resolution clip; an interpolator adds frames and an upscaler adds pixels. 24 fps 720p has 3.4× the pixels per second of 16 fps 480p (step 10). Interpolation must follow motion: a cross-fade left a ghost (brightest pixel 0.60 vs 0.92), while moving the ball halfway kept it whole. Distilled models also cut the number of denoising steps.'),
];

const VID_PRACTICE_CARDS = [
  card('P1. Video size', 'Ten seconds of 1080p video at 30 fps in RGB. How many numbers is one frame, how many is the whole video, and how many images is that?'),
  card('P2. Latent size', 'A video VAE keeps the first frame and shrinks time 4× after it, shrinks each side 8×, and keeps 16 channels. For 81 frames of 480 × 832, what is the latent shape and how many times fewer numbers?'),
  card('P3. Tokens and attention', 'Cut that latent into 2 × 2 patches. How many tokens per latent frame and in total, and how many attention pairs for full versus space-then-time attention?'),
  card('P4. Long video by chunks', 'A model makes 81 frames at 16 fps, and each new chunk reuses the last 5 frames of the one before. How many chunks does a 30 s video need?'),
  card('P5. Interpolation share', 'A model makes 4 s at 8 fps and an interpolator raises it to 24 fps. How many frames does each make, and what share of the final video comes from the interpolator?'),
  card('Say it out loud', 'In one minute: “How does a model like Sora or Veo turn a text prompt into a video, and what makes video harder than images?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-video-generation',
  code,
  factsTitle: 'Video generation',
  factsFoot: 'A video is many images that must agree. Models compress clips into a space-time latent, denoise all frames together with a transformer over space-time patches, and condition on text or a first frame. Attention cost, long clips and consistency are the limits; judge with clip-level scores such as FVD plus human review.',
  steps: [
  {
    label: 'Video',
    title: 'A video is a stack of images that must agree',
    kind: 'Concept',
    body: [
      'A video is frames × height × width × colour channels. Five seconds of 720p at 24 fps is 120 frames and <strong>331,776,000 numbers</strong>, 53 times one 1080p image. Size alone makes video the most expensive kind of generation.',
      'The second problem is agreement. Frames must show the same objects, light and background, and things must move smoothly and plausibly. The good news is that neighbouring frames repeat most of their content: in the toy clips, a frame differed from the next by 0.0341 per pixel on average, and from a frame of another clip by <strong>0.0765</strong>.',
      'The toy data for this lesson: a soft ball moving in a straight line and bouncing off the walls of a 12 × 12 frame, 8 frames per clip. Real clips move 1.04 px per frame with no bend in the path. Every model below is checked on <strong>ball shape</strong> (does each frame look right?) and <strong>motion</strong> (does the clip move right?).',
    ],
    example: { title: 'What a video must get right', steps: [
      'Each frame looks real.',
      'Objects keep their identity.',
      'Motion is smooth and physical.',
      'The whole clip matches the prompt.',
    ] },
    note: { title: 'In AI', text: 'Video tensors in PyTorch are usually (batch, channels, frames, height, width) for 3D convolutions, or (batch, frames, channels, height, width) in many video libraries. Check the order before you reshape.' },
    plain: [
      { term: 'frame rate (fps)', means: 'How many images are shown per second.', everyday: 'The pages per second of a flip book.', ai: '16, 24 or 30 fps.' },
      { term: 'temporal consistency', means: 'Frames agreeing with each other over time.', everyday: 'An actor not changing shirts between shots.', ai: 'What video models must learn.' },
    ],
    lines: part(1),
    facts: [
      { label: '5 s 720p', value: '331,776,000 numbers' },
      { label: 'vs one 1080p image', value: '53×' },
      { label: 'Change to next frame', value: '0.0341', hot: true },
      { label: 'Change to another clip', value: '0.0765' },
    ],
    view: () => row(
      table({ title: 'numbers to generate', cols: ['frames', 'numbers'],
        rows: [['1', '6,220,800'], ['120', '331,776,000'], ['150', '933,120,000']], lead: (i) => ['one 1080p image', '5 s 720p 24 fps', '5 s 1080p 30 fps'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_VIDEO, 'python', 'video_as_numbers.py'), output(OUT_VIDEO, { title: 'Output', tone: (i) => (i === 4 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'One by one',
    title: 'Perfect frames, broken video',
    kind: 'Step',
    body: [
      'The obvious shortcut is an image generator run once per frame. To see why it fails, use a perfect one: each frame is a real frame, taken from a different random clip at the same time step.',
      'Every frame passes the image check: ball shape <strong>1.000</strong>. The video fails: the ball jumps <strong>4.70 px</strong> per frame instead of 1.04, and its path bends by 8 px instead of 0. Real video models show the same failure as flicker, objects that change shape, and faces that change identity.',
      'So a video model must make frames that depend on each other. There are two main ways: make frames one after another, each from the ones before (step 4), or make all frames of a clip together (step 5).',
    ],
    example: { title: 'Signs of weak time modelling', steps: [
      'Flicker in textures and light.',
      'Objects appear, vanish or merge.',
      'Hands and faces change between frames.',
      'Motion that ignores gravity or contact.',
    ] },
    note: { title: 'Interview tip', text: 'A good one-liner: “Video quality is image quality plus temporal consistency, and a per-frame metric can only see the first.” Step 8 shows that with numbers.' },
    plain: [
      { term: 'flicker', means: 'Small random changes from frame to frame.', everyday: 'A light bulb about to fail.', ai: 'The classic per-frame artefact.' },
      { term: 'identity drift', means: 'A person or object slowly changing appearance.', everyday: 'A face in a dream.', ai: 'A long-video problem.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Ball shape', value: '1.000 both' },
      { label: 'Real motion', value: '1.04 px per frame' },
      { label: 'One by one', value: '4.70 px per frame', hot: true },
      { label: 'Path bend', value: '0 vs 8 px' },
    ],
    view: () => row(
      table({ title: '2,000 clips', cols: ['ball shape', 'px per frame', 'path bend'],
        rows: [['1.000', '1.04', '0.00'], ['1.000', '4.70', '8.02']], lead: (i) => ['real clips', 'frames made one by one'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_ONEBYONE, 'python', 'frame_by_frame.py'), output(OUT_ONEBYONE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Compress',
    title: 'Video autoencoders: compress space and time together',
    kind: 'Step',
    body: [
      'Like latent image diffusion (09 Image Generation), video models work in a compressed latent made by a <strong>video autoencoder</strong> (a VAE). Because neighbouring frames repeat, compressing space and time together beats compressing frames one by one.',
      'With the same number of values per clip (here PCA stands in for the autoencoder), joint compression rebuilt the clips with about half the error: 0.0092 vs 0.0148 at 16 numbers, and <strong>0.0042 vs 0.0090</strong> at 48. In the toy data the perfect latent is known, the ball’s x and y in each frame: 16 numbers instead of 1,152, 72× fewer, and the steps below use it.',
      'Real video VAEs keep the first frame and then shrink time <strong>4×</strong> and each side <strong>8×</strong>, with 16 channels. Five seconds of 720p goes from 331.8 million numbers to 7.1 million, about 46× fewer.',
    ],
    example: { title: 'A typical video latent', steps: [
      '121 frames → 31 latent frames.',
      '720 × 1280 → 90 × 160.',
      '3 colours → 16 channels.',
      'Decode once at the end.',
    ] },
    note: { title: 'In AI', text: 'Causal video VAEs encode the first frame on its own, so one model handles both images and videos, and image-to-video starts from an exact first-frame latent. Wan, HunyuanVideo and CogVideoX ship VAEs of this kind.' },
    plain: [
      { term: 'video VAE', means: 'An autoencoder that compresses whole clips into a small latent.', everyday: 'A zip file for video.', ai: '4× time, 8 × 8 space.' },
      { term: 'latent frame', means: 'One time step of the compressed clip, standing for several real frames.', everyday: 'A summary of a few seconds.', ai: '31 for 121 frames.' },
    ],
    lines: part(3),
    facts: [
      { label: '48 numbers, by frame', value: '0.0090 error' },
      { label: '48 numbers, together', value: '0.0042 error', hot: true },
      { label: 'Toy latent', value: '16 numbers, 72× fewer' },
      { label: 'Real video VAE', value: '~46× fewer' },
    ],
    view: () => row(
      table({ title: 'rebuild error at the same budget', cols: ['frame by frame', 'space and time'],
        rows: [['0.0148', '0.0092'], ['0.0090', '0.0042'], ['0.0044', '0.0018']], lead: (i) => ['16 numbers', '48 numbers', '96 numbers'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_COMPRESS, 'python', 'compress.py'), output(OUT_COMPRESS, { title: 'Output', tone: (i) => (i === 1 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Next frame',
    title: 'Frame after frame: autoregressive video drifts and fades',
    kind: 'Step',
    body: [
      'One way to keep frames consistent is to make them in order: predict the next frame from the last ones, add it, repeat. A small network learned this from two frames, and one step ahead it was nearly perfect: error <strong>0.0003</strong>.',
      'Rolled out on its own predictions, errors built up: the ball was 0.09 px off at frame 3, 1.36 px at frame 9 and <strong>3.73 px</strong> at frame 24. It also faded, from a brightest pixel of 0.92 in real frames to 0.80, because a model trained on squared error hedges by blurring when it is unsure.',
      'This is the same exposure problem as long text and sample-by-sample audio. Autoregressive video models fix it by predicting tokens or running diffusion for each new frame instead of one averaged guess, and by training on their own noisy outputs.',
    ],
    example: { title: 'Where frame-by-frame is used', steps: [
      'World models and game engines that react to input.',
      'Streaming or live video that cannot wait for a clip.',
      'Video prediction for robots and driving.',
      'Extending a clip forward.',
    ] },
    note: { title: 'Interview tip', text: 'Blurry predictions come from the loss, not the network size: squared error is lowest at the average of all likely futures, and an average of several positions is a smear. Sampling a future (diffusion, tokens) avoids it.' },
    plain: [
      { term: 'rollout', means: 'Running a model on its own outputs for many steps.', everyday: 'A rumour passed along a chain of people.', ai: 'Long-horizon prediction.' },
      { term: 'regression to the mean', means: 'A model under squared error predicting the average outcome.', everyday: 'A forecast of “partly cloudy” every day.', ai: 'Why predictions blur.' },
    ],
    lines: part(4),
    facts: [
      { label: 'One step ahead', value: '0.0003 error' },
      { label: 'Frame 9', value: '1.36 px off' },
      { label: 'Frame 24', value: '3.73 px off', hot: true },
      { label: 'Brightest pixel', value: '0.80 vs 0.92' },
    ],
    view: () => row(
      table({ title: '500 clips, rolled out from 2 real frames', cols: ['position off', 'brightest pixel'],
        rows: [['0.09 px', '0.91'], ['0.37 px', '0.86'], ['1.36 px', '0.83'], ['2.79 px', '0.81'], ['3.73 px', '0.80']], lead: (i) => ['frame 3', 'frame 5', 'frame 9', 'frame 17', 'frame 24'][i], rowTone: (i) => (i === 4 ? 'drop' : '') }),
      col(codeBox(PY_NEXT, 'python', 'next_frame.py'), output(OUT_NEXT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Diffusion',
    title: 'Latent video diffusion: denoise the whole clip at once',
    kind: 'Step',
    body: [
      'The approach behind Sora, Veo, Wan and HunyuanVideo: <strong>diffusion in the video latent</strong>, over all frames at once. Training adds noise to whole latent clips and teaches a network to predict it; generating starts from noise and removes it step by step, then the decoder turns the latent into frames.',
      'Because the frames are denoised together, each step sees all of them. Diffusing the whole clip gave smooth motion: <strong>0.91 px</strong> per frame with a path bend of 0.42 px. The same denoiser idea applied to each frame alone gave 4.67 px and a bend of <strong>8.05 px</strong>, the jumping of step 2 again.',
      'It took 100 network passes for 500 clips (0.24 s here). At real sizes each pass is a large transformer over a large latent, which is why a few seconds of video can take minutes on a GPU (step 7).',
    ],
    example: { title: 'Training one step', steps: [
      'Encode a clip to its latent.',
      'Pick a noise level t; add that much noise.',
      'Predict the noise, given t and the prompt.',
      'Loss: squared error against the true noise.',
    ] },
    note: { title: 'In AI', text: 'Many open video models are trained with flow matching, a close cousin of diffusion that learns a straight path from noise to data (09 Diffusion Models). The sampling loop and the role of the latent are the same.' },
    plain: [
      { term: 'latent video diffusion', means: 'Diffusion run on a compressed clip instead of raw frames.', everyday: 'Sculpting a small model before the full statue.', ai: 'Sora, Veo, Wan.' },
      { term: 'denoiser', means: 'The network that predicts the noise in a noisy input.', everyday: 'Cleaning a scratched photo.', ai: 'A diffusion transformer.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Real clips', value: '1.05 px, bend 0.00' },
      { label: 'Each frame alone', value: '4.67 px, bend 8.05' },
      { label: 'Whole clip', value: '0.91 px, bend 0.42', hot: true },
      { label: '500 clips', value: '100 passes, 0.24 s' },
    ],
    view: () => row(
      table({ title: '500 generated clips', cols: ['px per frame', 'path bend'],
        rows: [['1.05', '0.00'], ['4.67', '8.05'], ['0.91', '0.42']], lead: (i) => ['real clips', 'diffuse each frame alone', 'diffuse the whole clip'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_DIFF, 'python', 'latent_video_diffusion.py'), output(OUT_DIFF, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Conditioning',
    title: 'Text-to-video and image-to-video',
    kind: 'Step',
    body: [
      '<strong>Text-to-video</strong>: the denoiser also receives an embedding of the prompt. Here a label (right, down, left, up) stands in for the text, and the model was trained without it 10% of the time so that <strong>classifier-free guidance</strong> can push toward it.',
      'Without the label (guidance 0) the ball moved the asked way 23% of the time, about chance. With guidance 1 it did so <strong>98%</strong> of the time, and with 3, 100%, with the path bending slightly more (0.55 px vs 0.32). As with images, high guidance follows the prompt more closely but can cost naturalness.',
      '<strong>Image-to-video</strong> fixes the first frame and lets the model fill in the rest, like inpainting. Frame 1 matched exactly, but the first step was <strong>1.57 px</strong> against 0.98 px later: replacing a frame during sampling leaves a jolt. Real models are trained with the first frame as an extra input, which avoids it.',
    ],
    example: { title: 'Other kinds of conditioning', steps: [
      'Camera motion: pan, zoom, orbit.',
      'Motion paths or a reference video.',
      'Start and end frames (keyframes).',
      'Audio, for lip sync.',
    ] },
    note: { title: 'In AI', text: 'Video APIs and open pipelines expose the same knobs as images: prompt, negative prompt, guidance scale, number of steps and seed, plus frames, fps, resolution and an optional first image.' },
    plain: [
      { term: 'classifier-free guidance', means: 'Mixing the with-prompt and without-prompt predictions to push toward the prompt.', everyday: 'Turning up the volume on the instructions.', ai: 'guidance_scale.' },
      { term: 'image-to-video', means: 'Animating a given still image.', everyday: 'A photo that starts to move.', ai: 'I2V models.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Guidance 0', value: '23% the asked way' },
      { label: 'Guidance 1', value: '98%', hot: true },
      { label: 'Guidance 3', value: '100%, bend 0.55' },
      { label: 'Image-to-video jolt', value: '1.57 vs 0.98 px' },
    ],
    view: () => row(
      table({ title: '400 clips, 100 per direction', cols: ['moves the asked way', 'path bend'],
        rows: [['23%', '0.43'], ['98%', '0.32'], ['100%', '0.55']], lead: (i) => ['guidance 0', 'guidance 1', 'guidance 3'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_COND, 'python', 'conditioning.py'), output(OUT_COND, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Transformer',
    title: 'Space-time transformers and the cost of attention',
    kind: 'Step',
    body: [
      'Large video models are <strong>diffusion transformers</strong>: the latent is cut into small space-time patches, each patch becomes a token, and attention lets every token see the others. Five seconds of 720p gives 31 latent frames × 3,600 patches = <strong>111,600 tokens</strong>, longer than a long LLM prompt.',
      'Attention cost grows with the square of the tokens: full space-time attention needs 1.25 × 10¹⁰ pairs. <strong>Factorised</strong> attention (within each frame, then across time at each place) needs 4.05 × 10⁸, <strong>31× fewer</strong>, at some cost to how freely distant moments and places interact.',
      'Measured on this CPU, doubling the tokens from 4,096 to 8,192 took attention from 11.4 ms to 46.8 ms, about 4×. At that rate one full attention over 111,600 tokens would take about 9 s, for every head, layer and denoising step. That is why video models need many GPUs, memory-saving attention kernels and short clips.',
    ],
    example: { title: 'Ways to cut the cost', steps: [
      'Stronger VAE compression (fewer tokens).',
      'Factorised or windowed attention.',
      'FlashAttention-style kernels.',
      'Fewer denoising steps (distillation).',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to estimate tokens: frames ÷ time compression × (height ÷ 8 ÷ patch) × (width ÷ 8 ÷ patch). Then say that cost grows with the square of that number for full attention.' },
    plain: [
      { term: 'space-time patch', means: 'A small block of the latent across a few pixels and frames.', everyday: 'One tile of a moving mosaic.', ai: 'A video token.' },
      { term: 'factorised attention', means: 'Attending within a frame and across time separately.', everyday: 'Reading each row, then each column, of a table.', ai: 'Spatial + temporal layers.' },
    ],
    lines: part(7),
    facts: [
      { label: '5 s 720p', value: '111,600 tokens' },
      { label: 'Full attention', value: '1.25 × 10¹⁰ pairs' },
      { label: 'Factorised', value: '31× fewer', hot: true },
      { label: '2× tokens', value: '~4× time' },
    ],
    view: () => row(
      table({ title: 'attention on this CPU (1 head, 64 dims)', cols: ['time'],
        rows: [['4.9 ms'], ['11.4 ms'], ['46.8 ms']], lead: (i) => ['2,048 tokens', '4,096 tokens', '8,192 tokens'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_DIT, 'python', 'attention_cost.py'), output(OUT_DIT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Evaluate',
    title: 'Evaluating video: per-frame scores miss motion',
    kind: 'Step',
    body: [
      '<strong>FVD</strong> (Fréchet video distance) is FID for whole clips: embed each clip with a network trained on videos, fit a Gaussian to the real and to the generated embeddings, and measure the distance. Here a frame’s features are its ball position and brightness, and a clip’s features are the positions across all 8 frames.',
      'Frames made one by one scored <strong>0.04</strong> on the per-frame distance, as good as real, and <strong>90.4</strong> on the clip distance, against 1.6 for real clips. Diffusing each frame alone was the same (0.03 and 88.9). Only the clip-level score saw the broken motion.',
      'The whole-clip diffusion model scored 3.2, close to real. The next-frame model looked fine over frames 1–8 (1.0) but its frames 17–24 showed the fading on the per-frame score (0.29). In practice teams pair FVD with human ratings, prompt-match scores and benchmark suites that test motion, physics and identity.',
    ],
    example: { title: 'A video scorecard', steps: [
      'Human preference, side by side.',
      'FVD on a fixed prompt set.',
      'Prompt match (CLIP-style scores per frame).',
      'Checks: flicker, identity, physics, text.',
    ] },
    note: { title: 'In AI', text: 'Benchmark suites such as VBench split quality into many measured parts (subject consistency, motion smoothness, dynamics, aesthetics, prompt match) instead of one number. Cherry-picked demo clips say little about the average output.' },
    plain: [
      { term: 'FVD', means: 'Fréchet distance between embeddings of real and generated clips.', everyday: 'Comparing two playlists by their overall feel.', ai: 'Lower is better.' },
      { term: 'per-frame metric', means: 'A score computed on single frames and averaged.', everyday: 'Judging a film from stills.', ai: 'FID on frames.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Real clips', value: 'clip distance 1.6' },
      { label: 'One by one, per frame', value: '0.04' },
      { label: 'One by one, clip', value: '90.4', hot: true },
      { label: 'Whole-clip diffusion', value: '3.2' },
    ],
    view: () => row(
      table({ title: 'distance from 500 real clips', cols: ['per frame', 'clip (FVD-style)'],
        rows: [['0.13', '1.6'], ['0.04', '90.4'], ['0.02', '1.0'], ['0.29', '3.2'], ['0.03', '88.9'], ['0.30', '3.2']], lead: (i) => ['real, other clips', 'frames one by one', 'next-frame, 1–8', 'next-frame, 17–24', 'each frame alone', 'whole clip'][i], rowTone: (i) => (i === 1 || i === 4 ? 'drop' : i === 5 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'evaluate_video.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 1 || i === 4 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Long video',
    title: 'Longer videos: chunks linked by shared frames',
    kind: 'Step',
    body: [
      'Models are trained on short clips, often 5–10 s, because cost grows fast with length. Longer videos are made in <strong>chunks</strong>: generate one clip, then generate the next with its first frames fixed to the last frames of the one before (a sliding window).',
      'Four chunks of 8 frames made 26 frames. Made independently, the ball jumped <strong>4.56 px</strong> at each seam. Linked by 2 shared frames, the jump fell to <strong>1.52 px</strong>, close to the 0.93 px steps inside a chunk. The leftover jolt is the same replacement effect as in step 6.',
      'Over minutes, small errors still build up: characters change, scenes drift. Systems add memory of earlier frames, keyframes planned first and then filled in, and re-use of a reference image of each character.',
    ],
    example: { title: 'Making a 60 s video', steps: [
      'Plan shots and keyframes from the script.',
      'Generate each shot, 5–10 s.',
      'Link shots by shared frames or cuts.',
      'Interpolate and upscale (step 10).',
    ] },
    note: { title: 'Interview tip', text: 'If asked how to make a long, consistent video, mention three things: conditioning each chunk on the previous frames, a fixed reference for each character, and editing between shots, since real films cut between short shots too.' },
    plain: [
      { term: 'sliding window', means: 'Generating overlapping pieces, each started from the end of the last.', everyday: 'Laying floor tiles row by row.', ai: 'Long-video generation.' },
      { term: 'seam', means: 'Where one chunk meets the next.', everyday: 'The join between two sheets of wallpaper.', ai: 'Where jumps appear.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Inside a chunk', value: '0.93 px steps' },
      { label: 'Independent seams', value: '4.56 px' },
      { label: 'Linked seams', value: '1.52 px', hot: true },
      { label: 'Length', value: '26 frames from 4 chunks' },
    ],
    view: () => row(
      table({ title: '300 videos of 26 frames', cols: ['inside a chunk', 'across a seam'],
        rows: [['0.92 px', '4.56 px'], ['0.93 px', '1.52 px']], lead: (i) => ['independent chunks', 'linked by 2 frames'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_LONG, 'python', 'long_video.py'), output(OUT_LONG, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : 'keep') })),
    ),
  },
  {
    label: 'Cascade',
    title: 'Interpolation and cascades: make less, fill in the rest',
    kind: 'Step',
    body: [
      'Production systems rarely make every final pixel with the big model. A <strong>cascade</strong> makes a short clip at low frame rate and resolution, then an <strong>interpolator</strong> adds frames between and an <strong>upscaler</strong> adds pixels. 24 fps 720p has 3.4× the pixels per second of 16 fps 480p.',
      'Interpolation must follow motion. Making frame 2 from frames 1 and 3 by a <strong>cross-fade</strong> left two half-bright balls: brightest pixel 0.60 against 0.92, ball shape 0.920. Moving the ball halfway, which is what optical-flow interpolators do, kept a whole ball (0.92, 1.000). The clip diffusion model can also fill the gap (0.34 px off).',
      'Shipping video also needs care beyond quality: label AI video, add provenance such as C2PA content credentials or a watermark, block real people’s likeness without consent, and review outputs for harmful content.',
    ],
    example: { title: 'A typical pipeline', steps: [
      'Base model: 5 s, 16 fps, 480p.',
      'Interpolator: 16 → 24 fps.',
      'Upscaler: 480p → 720p or 1080p.',
      'Provenance label, then deliver.',
    ] },
    note: { title: 'In AI', text: 'Hosted video APIs are asynchronous: you submit a job, poll or receive a webhook, then download the file, often after a minute or more. Design the product around the wait: show progress, allow cancel, and cache results.' },
    plain: [
      { term: 'frame interpolation', means: 'Making in-between frames from the frames around them.', everyday: 'Drawing the middle pose between two cartoon keyframes.', ai: 'RIFE, FILM.' },
      { term: 'cascade', means: 'A chain of models, each refining the last one’s output.', everyday: 'A rough sketch, then inking, then colour.', ai: 'Base model → interpolate → upscale.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Cross-fade', value: 'brightest 0.60, ghost' },
      { label: 'Follow the motion', value: 'brightest 0.92', hot: true },
      { label: 'Diffusion fill', value: '0.34 px off' },
      { label: '720p 24 vs 480p 16', value: '3.4× pixels' },
    ],
    view: () => row(
      col(
        table({ title: 'frame 2 made from frames 1 and 3', cols: ['ball shape', 'brightest'],
          rows: [['1.000', '0.92'], ['0.920', '0.60'], ['1.000', '0.92'], ['1.000', '0.92']], lead: (i) => ['real frame 2', 'cross-fade', 'move halfway', 'clip diffusion'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
        callout('Video is image generation plus time: compress clips into a space-time latent, denoise all frames together, link chunks for length, and fill frames and pixels cheaply at the end. Judge whole clips, not single frames.', 'hot'),
      ),
      col(codeBox(PY_CASCADE, 'python', 'interpolate_and_cascade.py'), output(OUT_CASCADE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about video generation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5, 7 and 8 come up most: why frame-by-frame fails, how latent video diffusion works, why attention cost limits video length and resolution, and why evaluation must look at whole clips. Be ready to estimate token counts for a clip.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: which video API or open model you would use, how you would handle long jobs (queues, webhooks, progress), how you would keep characters consistent across shots, and how you would label and review generated video.' },
    view: () => row(col(...VID_QA.slice(0, 5)), col(...VID_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is video size; 2 is latent size; 3 is tokens and attention; 4 is chunks for a long video; 5 is interpolation share.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Make the toy data harder: two balls of different colours, or a ball that speeds up under gravity. Train a small video VAE (3D convolutions) on the frames instead of using the known positions, run the same latent diffusion, and check whether both balls keep their colour and the fall stays smooth.' },
    lines: part(11),
    view: () => row(
      col(...VID_PRACTICE_CARDS),
      col(
        codeBox(VID_PY_PRACTICE, 'python', 'practice.py'),
        output(VID_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
