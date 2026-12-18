// 09 · Audio Generation: how machines make speech and music, each idea run for
// real on small sounds. Sound as samples (sample rate, Nyquist, bit depth),
// spectrograms and mel bands, vocoders and the missing phase, WaveNet-style
// sample-by-sample models and mu-law, drift and conditioning, neural audio
// codecs with residual vector quantisation, audio language models over codec
// tokens and the delay pattern, a full text-to-speech pipeline, evaluation
// (recogniser errors, speaker similarity, FAD) and shipping concerns
// (streaming and watermarks). 09 Image Generation and 09 Diffusion Models
// cover the generator families; 07 and 08 cover the token-by-token idea.
//
// Every output below was printed by Python 3.13 with NumPy 2.5, SciPy 1.18,
// PyTorch 2.15.0 and scikit-learn 1.10 on a 4-core CPU (run, not typed). The
// sounds are made in code (tones, a voice-like buzz and five vowels built from
// their measured formants), so nothing is downloaded and every model trains in
// minutes; real systems use the same ideas on thousands of hours of audio.
// Timings vary by run. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SAMPLES = String.raw`# Sound is air pressure over time. A microphone measures it thousands of times per second,
# so a recording is a long list of numbers, one per sample.
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import signal
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
SR = 16000                                   # samples per second (speech models use 16k or 24k)
t = np.arange(SR) / SR                       # one second of time stamps
a440 = 0.5 * np.sin(2 * np.pi * 440 * t)     # the note A, 440 vibrations per second
print(f'1 s of a 440 Hz tone at {SR:,} Hz = {a440.size:,} numbers')
for name, sr, bits, ch in (('phone call', 8000, 8, 1), ('speech model', 16000, 16, 1), ('CD music', 44100, 16, 2)):
    print(f'{name:<13} {sr:>6,} Hz x {bits:>2} bit x {ch} ch = {sr * bits * ch / 1000:>6,.0f} kbit/s; 10 s = {sr * ch * 10:>7,} samples')
def peak(x, sr=SR):                          # the loudest frequency in a signal
    f = np.abs(np.fft.rfft(x)); return np.fft.rfftfreq(x.size, 1 / sr)[f.argmax()]
# Nyquist: a sample rate can only hold frequencies below half of it. Higher ones fold back (aliasing).
for f0 in (3000, 7000, 9000, 12000):
    print(f'a {f0:>6,} Hz tone sampled at 16 kHz reads as {peak(np.sin(2 * np.pi * f0 * t)):>6,.0f} Hz')
# Bit depth: rounding each sample to 2^bits levels adds noise.
def snr(clean, x): return 10 * np.log10(np.sum(clean ** 2) / np.sum((clean - x) ** 2))
for bits in (4, 8, 16):
    q = np.round(a440 * 2 ** (bits - 1)) / 2 ** (bits - 1)
    print(f'{bits:>2}-bit samples: {2 ** bits:>6,} levels, signal-to-noise {snr(a440, q):5.1f} dB')`;
const OUT_SAMPLES = String.raw`1 s of a 440 Hz tone at 16,000 Hz = 16,000 numbers
phone call     8,000 Hz x  8 bit x 1 ch =     64 kbit/s; 10 s =  80,000 samples
speech model  16,000 Hz x 16 bit x 1 ch =    256 kbit/s; 10 s = 160,000 samples
CD music      44,100 Hz x 16 bit x 2 ch =  1,411 kbit/s; 10 s = 882,000 samples
a  3,000 Hz tone sampled at 16 kHz reads as  3,000 Hz
a  7,000 Hz tone sampled at 16 kHz reads as  7,000 Hz
a  9,000 Hz tone sampled at 16 kHz reads as  7,000 Hz
a 12,000 Hz tone sampled at 16 kHz reads as  4,000 Hz
 4-bit samples:     16 levels, signal-to-noise  20.4 dB
 8-bit samples:    256 levels, signal-to-noise  44.7 dB
16-bit samples: 65,536 levels, signal-to-noise  91.9 dB`;
const PY_SPEC = String.raw`# A spectrogram cuts the sound into short overlapping windows and takes the FFT of each window:
# frequency on one axis, time on the other. The window length trades one for the other.
two = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 470 * t)    # two notes 30 Hz apart
click = np.zeros(SR); click[8000] = 1.0                              # one click at 0.5 s
for win in (256, 1024, 4096):
    f, _, Z = signal.stft(two, SR, nperseg=win); mag = np.abs(Z).mean(1)
    band = (f > 300) & (f < 700); peaks = len(signal.find_peaks(mag[band])[0])
    _, tt, C = signal.stft(click, SR, nperseg=win); e = np.abs(C).sum(0)
    smear = (e > e.max() / 2).sum() * (tt[1] - tt[0]) * 1000
    print(f'window {win:>4} = {win / SR * 1000:5.1f} ms: bins {SR / win:5.1f} Hz apart, '
          f'{peaks} peak(s) for the two notes, click spread over {smear:4.0f} ms')
# Speech and music models use about 80 mel bands: narrow at low pitch, wide at high pitch, like the ear.
mel = lambda hz: 2595 * np.log10(1 + hz / 700)
edges = 700 * (10 ** (np.linspace(0, mel(SR / 2), 82) / 2595) - 1)
print(f'1024-point FFT: {1024 // 2 + 1} bins, each {SR / 1024:.1f} Hz wide; 80 mel bands: '
      f'the first {edges[2] - edges[0]:.0f} Hz wide, the last {edges[-1] - edges[-3]:,.0f} Hz wide')
hop = 256
print(f'hop {hop} samples = {SR / hop:.1f} frames per second; 10 s as an 80-band mel spectrogram = '
      f'{int(10 * SR / hop)} x 80 = {int(10 * SR / hop) * 80:,} numbers vs {10 * SR:,} samples')`;
const OUT_SPEC = String.raw`window  256 =  16.0 ms: bins  62.5 Hz apart, 1 peak(s) for the two notes, click spread over   16 ms
window 1024 =  64.0 ms: bins  15.6 Hz apart, 2 peak(s) for the two notes, click spread over   32 ms
window 4096 = 256.0 ms: bins   3.9 Hz apart, 2 peak(s) for the two notes, click spread over  128 ms
1024-point FFT: 513 bins, each 15.6 Hz wide; 80 mel bands: the first 45 Hz wide, the last 525 Hz wide
hop 256 samples = 62.5 frames per second; 10 s as an 80-band mel spectrogram = 625 x 80 = 50,000 numbers vs 160,000 samples`;
const PY_VOC = String.raw`# A spectrogram keeps how loud each frequency is (magnitude) and drops the phase. Most generators
# output a spectrogram, so turning it back into sound (vocoding) means inventing the phase.
def voice(f0=150, dur=1.0, seed=0):          # a buzzy voice-like tone: 19 harmonics, slight vibrato
    tt = np.arange(int(SR * dur)) / SR
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.02 * np.sin(2 * np.pi * 5 * tt))) / SR
    env = np.minimum(1, tt * 20) * np.minimum(1, (dur - tt) * 20)
    return 0.3 * env * sum(np.sin(k * ph) / k for k in range(1, 20))
v = voice()
N, H = 1024, 256
def stft(x): return signal.stft(x, SR, nperseg=N, noverlap=N - H)[2]
def istft(Z, n=SR):
    y = signal.istft(Z, SR, nperseg=N, noverlap=N - H)[1]; return np.pad(y, (0, max(0, n - y.size)))[:n]
M = np.abs(stft(v))
def spec_err(y, M=M): return np.linalg.norm(np.abs(stft(y)) - M) / np.linalg.norm(M)   # 0 = same magnitudes
def griffin_lim(M, iters, n=SR):             # guess a phase, then repeatedly make it consistent
    Z = M * np.exp(2j * np.pi * np.random.default_rng(0).random(M.shape))
    for _ in range(iters): Z = M * np.exp(1j * np.angle(stft(istft(Z, n))))
    return istft(Z, n)
true = istft(stft(v))
print(f'true phase:   spectrogram error {spec_err(true):.3f}, largest sample difference {np.abs(v - true).max():.0e}')
print(f'zero phase:   spectrogram error {spec_err(istft(M + 0j)):.3f}')
print(f'random phase: spectrogram error {spec_err(istft(M * np.exp(2j * np.pi * np.random.rand(*M.shape)))):.3f}')
for it in (10, 50, 200):
    t0 = time.time(); y = griffin_lim(M, it)
    print(f'Griffin-Lim {it:>3} rounds: spectrogram error {spec_err(y):.3f}, {time.time() - t0:.2f} s for 1 s of audio')`;
const OUT_VOC = String.raw`true phase:   spectrogram error 0.000, largest sample difference 2e-16
zero phase:   spectrogram error 0.926
random phase: spectrogram error 0.660
Griffin-Lim  10 rounds: spectrogram error 0.227, 0.02 s for 1 s of audio
Griffin-Lim  50 rounds: spectrogram error 0.107, 0.12 s for 1 s of audio
Griffin-Lim 200 rounds: spectrogram error 0.040, 0.48 s for 1 s of audio`;
const PY_WAVENET = String.raw`# Sample-by-sample models (WaveNet, 2016) predict each sample as one of 256 classes. Mu-law spends
# the 256 levels unevenly, finer near zero, so quiet sounds keep their detail.
def mu_enc(x, mu=255): return np.round((np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu) + 1) / 2 * mu).astype(int)
def mu_dec(c, mu=255): y = c / mu * 2 - 1; return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu
for level in (0.5, 0.05, 0.005):
    x = v / np.abs(v).max() * level
    lin = np.round(x * 128) / 128
    print(f'peak level {level:<5}: linear 8-bit {snr(x, lin):5.1f} dB, mu-law 8-bit {snr(x, mu_dec(mu_enc(x))):5.1f} dB')
print(f'mu-law classes for 0.001, 0.01, 0.1, 0.5: {mu_enc(np.array([0.001, 0.01, 0.1, 0.5])).tolist()} (silence = 128)')
# A causal convolution sees only the past. Doubling the dilation each layer grows the view fast.
for layers in (10, 20, 30):
    rf = sum(2 ** (i % 10) for i in range(layers)) + 1
    print(f'{layers} layers, kernel 2, dilation 1, 2, 4 ... 512 repeated: sees {rf:,} samples = {rf / SR * 1000:.0f} ms')
print(f'one model pass per sample: 10 s of 16 kHz audio = {10 * SR:,} passes in a row')`;
const OUT_WAVENET = String.raw`peak level 0.5  : linear 8-bit  40.7 dB, mu-law 8-bit  38.2 dB
peak level 0.05 : linear 8-bit  20.7 dB, mu-law 8-bit  36.6 dB
peak level 0.005: linear 8-bit   0.5 dB, mu-law 8-bit  29.9 dB
mu-law classes for 0.001, 0.01, 0.1, 0.5: [133, 157, 203, 239] (silence = 128)
10 layers, kernel 2, dilation 1, 2, 4 ... 512 repeated: sees 1,024 samples = 64 ms
20 layers, kernel 2, dilation 1, 2, 4 ... 512 repeated: sees 2,047 samples = 128 ms
30 layers, kernel 2, dilation 1, 2, 4 ... 512 repeated: sees 3,070 samples = 192 ms
one model pass per sample: 10 s of 16 kHz audio = 160,000 passes in a row`;
const PY_DRIFT = String.raw`# Train a tiny sample-by-sample model: from the last 128 samples (as mu-law classes), predict the
# next sample's class. The data: 0.5 s notes of the C major scale with the voice-like sound.
PITCH = [262, 294, 330, 349, 392, 440, 494, 523]
def notes(n, seed):
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        f0 = PITCH[i % 8] * (1 + 0.01 * r.standard_normal())
        out.append(voice(f0, 0.5) * r.uniform(0.6, 1.2) + 0.002 * r.standard_normal(SR // 2))
    return np.stack(out)
def pitch(x):                                  # strongest repeat period between 1 and 12.5 ms
    x = x - x.mean(); ac = np.correlate(x, x, 'full')[x.size - 1:]
    lo, hi = SR // 1000, SR // 80; return SR / (lo + ac[lo:hi].argmax())
train_notes = notes(64, 1); C = 128
codes = torch.tensor(mu_enc(np.clip(train_notes, -1, 1))); note_id = torch.arange(64) % 8
def train_wave(cond):                          # cond: also tell the model which note it is playing
    m = nn.Sequential(nn.Linear(C + 8 * cond, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256))
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for step in range(3000):
        i = torch.randint(0, 64, (512,)); j = torch.randint(C, SR // 2, (512,))
        ctx = codes[i[:, None], j[:, None] - C + torch.arange(C)] / 127.5 - 1
        if cond: ctx = torch.cat([ctx, F.one_hot(note_id[i], 8).float()], 1)
        loss = F.cross_entropy(m(ctx), codes[i, j]); opt.zero_grad(); loss.backward(); opt.step()
    return m, loss.item() / math.log(2)
def generate_samples(m, seed_codes, n, k=None, temp=0.7):
    out = list(seed_codes)
    with torch.no_grad():
        for _ in range(n):
            ctx = torch.tensor(out[-C:], dtype=torch.float32)[None] / 127.5 - 1
            if k is not None: ctx = torch.cat([ctx, F.one_hot(torch.tensor([k]), 8).float()], 1)
            p = F.softmax(m(ctx)[0] / temp, -1); out.append(torch.multinomial(p, 1).item())
    return mu_dec(np.array(out[len(seed_codes):]))
test_notes = notes(8, 2)
print(f'target pitches: {", ".join(map(str, PITCH))} Hz (the pitch reader rounds to whole-sample periods, about 2% at high notes)')
for cond in (0, 1):
    m, bits = train_wave(cond)
    print(f'{["no note given", "told the note"][cond]}: next-sample loss {bits:.2f} bits per sample (guessing among 256 = 8.00)')
    ends, t0 = [], time.time()
    for k in range(8):
        g = generate_samples(m, mu_enc(test_notes[k, 4000:4000 + C]).tolist(), SR // 4, k if cond else None)
        ends.append(pitch(g[-800:]))
    ok = sum(abs(e / p - 1) < 0.04 for e, p in zip(ends, PITCH))
    print(f'  pitch in the last 50 ms of 0.25 s: {", ".join(f"{e:.0f}" for e in ends)} Hz; '
          f'{ok} of 8 notes still on pitch; {(time.time() - t0) / 8:.2f} s to make each 0.25 s')
    if not cond: wave_free = m
wave_model = m`;
const OUT_DRIFT = String.raw`target pitches: 262, 294, 330, 349, 392, 440, 494, 523 Hz (the pitch reader rounds to whole-sample periods, about 2% at high notes)
no note given: next-sample loss 2.79 bits per sample (guessing among 256 = 8.00)
  pitch in the last 50 ms of 0.25 s: 271, 302, 296, 327, 302, 444, 533, 533 Hz; 4 of 8 notes still on pitch; 0.45 s to make each 0.25 s
told the note: next-sample loss 2.89 bits per sample (guessing among 256 = 8.00)
  pitch in the last 50 ms of 0.25 s: 258, 271, 286, 340, 400, 444, 500, 533 Hz; 6 of 8 notes still on pitch; 0.55 s to make each 0.25 s`;
const PY_CODEC = String.raw`# A neural audio codec (SoundStream, EnCodec, Mimi) turns sound into a few tokens per frame.
# Its key part is residual vector quantisation (RVQ): codebook 1 picks the nearest of 256 stored
# frames, codebook 2 encodes what is left over, and so on. Here the "encoder" is just 32-sample
# chunks (2 ms); a real codec also learns an encoder and decoder around the RVQ.
FR = 32
def frames(x): return torch.tensor(x[:, :x.shape[1] // FR * FR].reshape(-1, FR), dtype=torch.float32)
def kmeans(X, k=256, iters=25):
    g = torch.Generator().manual_seed(0); cb = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, cb).argmin(1)
        for j in range(k):
            if (a == j).any(): cb[j] = X[a == j].mean(0)
    return cb
Xf, books, res = frames(train_notes), [], frames(train_notes)
for level in range(8):
    cb = kmeans(res); books.append(cb); res = res - cb[torch.cdist(res, cb).argmin(1)]
def rvq_encode(x, n):                          # -> (frames, n) token ids
    res, ids = frames(x), []
    for cb in books[:n]:
        i = torch.cdist(res, cb).argmin(1); ids.append(i); res = res - cb[i]
    return torch.stack(ids, 1)
def rvq_decode(ids): return sum(books[l][ids[:, l]] for l in range(ids.shape[1])).reshape(-1).numpy()
xt = test_notes[:, :SR // 2 // FR * FR]
for n in (1, 2, 4, 8):
    ids = rvq_encode(test_notes, n); y = rvq_decode(ids)
    print(f"{n} codebook{'s' if n > 1 else ' '}: " f'{SR // FR} frames/s x {n} token(s) x 8 bits = {SR // FR * n * 8 / 1000:>4.0f} kbit/s, '
          f'signal-to-noise {snr(xt.reshape(-1), y):5.1f} dB')
print(f'for scale: 16-bit samples 256 kbit/s, mu-law 8-bit {snr(xt.reshape(-1), mu_dec(mu_enc(xt.reshape(-1)))):.1f} dB at 128 kbit/s')
for name, hz, books_n, bits in (('EnCodec 24 kHz', 75, 8, 10), ('Mimi (Moshi)', 12.5, 8, 11), ('DAC 44 kHz', 86, 9, 10)):
    print(f'{name:<15} {hz:>5} frames/s x {books_n} codebooks x {bits} bits = {hz * books_n * bits / 1000:4.1f} kbit/s, {hz * books_n:>4.0f} tokens per second')`;
const OUT_CODEC = String.raw`1 codebook : 500 frames/s x 1 token(s) x 8 bits =    4 kbit/s, signal-to-noise  13.9 dB
2 codebooks: 500 frames/s x 2 token(s) x 8 bits =    8 kbit/s, signal-to-noise  18.9 dB
4 codebooks: 500 frames/s x 4 token(s) x 8 bits =   16 kbit/s, signal-to-noise  24.5 dB
8 codebooks: 500 frames/s x 8 token(s) x 8 bits =   32 kbit/s, signal-to-noise  30.2 dB
for scale: 16-bit samples 256 kbit/s, mu-law 8-bit 37.9 dB at 128 kbit/s
EnCodec 24 kHz     75 frames/s x 8 codebooks x 10 bits =  6.0 kbit/s,  600 tokens per second
Mimi (Moshi)     12.5 frames/s x 8 codebooks x 11 bits =  1.1 kbit/s,  100 tokens per second
DAC 44 kHz         86 frames/s x 9 codebooks x 10 bits =  7.7 kbit/s,  774 tokens per second`;
const PY_ALM = String.raw`# An audio language model (AudioLM, MusicGen, Moshi) predicts codec tokens instead of samples.
# Each frame has several tokens (one per codebook). Ways to order them:
T, K = 30 * 75, 8                                    # 30 s of EnCodec frames, 8 codebooks
print(f'30 s of music = {T:,} frames x {K} codebooks = {T * K:,} tokens. Model passes needed: '
      f'flattened one by one {T * K:,}; all codebooks at once {T:,}; delay pattern {T + K - 1:,}')
# Train a small token model on our 2-codebook codec. Context: the last 16 frames, plus which note
# to play (the "prompt"). Parallel: predict both tokens of frame t. Delay: predict token 1 of
# frame t and token 2 of frame t-1, so token 2 is chosen after token 1 of its own frame is known.
L = 16
tok_tr, tok_te = rvq_encode(notes(512, 5), 2).reshape(512, -1, 2), rvq_encode(test_notes, 2).reshape(8, -1, 2)
NF = tok_tr.shape[1]
class TokenLM(nn.Module):
    def __init__(s):
        super().__init__(); s.e1, s.e2 = nn.Embedding(256, 32), nn.Embedding(256, 32)
        s.body = nn.Sequential(nn.Linear(L * 64 + 8, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.3)); s.h1, s.h2 = nn.Linear(512, 256), nn.Linear(512, 256)
    def forward(s, c1, c2, note):
        h = s.body(torch.cat([s.e1(c1).flatten(1), s.e2(c2).flatten(1), F.one_hot(note, 8).float()], 1)); return s.h1(h), s.h2(h)
def batch(tok, i, t, delay):
    r = torch.arange(L)
    c1 = tok[i[:, None], t[:, None] - L + r, 0]; c2 = tok[i[:, None], t[:, None] - L - delay + r, 1]
    return c1, c2, tok[i, t, 0], tok[i, t - delay, 1]
def train_tokens(delay):
    m = TokenLM(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for step in range(4000):
        i = torch.randint(0, 512, (256,)); t = torch.randint(L + 1, NF, (256,))
        c1, c2, y1, y2 = batch(tok_tr, i, t, delay); o1, o2 = m(c1, c2, i % 8)
        loss = F.cross_entropy(o1, y1) + F.cross_entropy(o2, y2); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        i = torch.arange(8).repeat_interleave(200); t = torch.randint(L + 1, NF, (1600,))
        c1, c2, y1, y2 = batch(tok_te, i, t, delay); o1, o2 = m(c1, c2, i)
    return m, F.cross_entropy(o1, y1).item() / math.log(2), F.cross_entropy(o2, y2).item() / math.log(2)
def generate_tokens(m, k, n, delay, temp=0.7):
    c1 = tok_te[k, 125:125 + L + 1, 0].tolist(); c2 = tok_te[k, 125:125 + L + 1 - delay, 1].tolist()
    with torch.no_grad():
        for _ in range(n + delay):
            o1, o2 = m(torch.tensor([c1[-L:]]), torch.tensor([c2[-L:]]), torch.tensor([k]))
            c1.append(torch.multinomial(F.softmax(o1[0] / temp, -1), 1).item()); c2.append(torch.multinomial(F.softmax(o2[0] / temp, -1), 1).item())
    n1 = len(c1) - delay; ids = torch.tensor([c1[L + 1:n1], c2[L + 1 - delay:n1 - delay]]).T
    return rvq_decode(ids)
for delay, name in ((0, 'parallel'), (1, 'delay   ')):
    m, b1, b2 = train_tokens(delay); ends, t0 = [], time.time()
    for k in range(8): ends.append(pitch(generate_tokens(m, k, 125, delay)[-800:]))
    ok = sum(abs(e / p - 1) < 0.04 for e, p in zip(ends, PITCH))
    print(f'{name}: held-out loss token 1 {b1:.2f} bits, token 2 {b2:.2f} bits (of 8); '
          f'{ok} of 8 notes on pitch; {125 + delay} passes, {(time.time() - t0) / 8 * 1000:.0f} ms per 0.25 s')
print(f'the sample-by-sample model in step 5 needed {SR // 4:,} passes for the same 0.25 s')`;
const OUT_ALM = String.raw`30 s of music = 2,250 frames x 8 codebooks = 18,000 tokens. Model passes needed: flattened one by one 18,000; all codebooks at once 2,250; delay pattern 2,257
parallel: held-out loss token 1 1.93 bits, token 2 4.45 bits (of 8); 4 of 8 notes on pitch; 125 passes, 53 ms per 0.25 s
delay   : held-out loss token 1 1.99 bits, token 2 3.56 bits (of 8); 6 of 8 notes on pitch; 126 passes, 45 ms per 0.25 s
the sample-by-sample model in step 5 needed 4,000 passes for the same 0.25 s`;
const PY_TTS = String.raw`# Text to speech, the classic pipeline: text -> phonemes -> how long each lasts -> mel frames ->
# vocoder -> sound. A toy language of 5 vowels. A vowel is a buzz from the vocal folds (the pitch,
# set by the speaker) shaped by two mouth resonances called formants (set by the vowel). The two
# formants per vowel are the classic measured averages for male speakers.
VOW = {'a': (730, 1090), 'e': (530, 1840), 'i': (270, 2290), 'o': (570, 840), 'u': (300, 870)}
VLEN = {'a': 0.20, 'e': 0.15, 'i': 0.10, 'o': 0.18, 'u': 0.12}       # typical seconds per vowel
SPK = {'low voice': 120, 'high voice': 210}
def say(word, f0, r, dur_scale=1.0):          # the "recording" of a speaker saying a word
    segs, labels, ph = [], [], 0.0
    for c in word:
        n = int(VLEN[c] * dur_scale * (1 + 0.1 * r.standard_normal()) * SR); k = np.arange(1, int(4000 / f0))
        gain = sum(1 / (1 + ((k * f0 - F_) / 80) ** 2) for F_ in VOW[c]) / k ** 0.5
        tt = np.arange(n) / SR; segs.append((gain[:, None] * np.sin(k[:, None] * (2 * np.pi * f0 * tt + ph))).sum(0))
        ph += 2 * np.pi * f0 * n / SR; labels += [c] * n
    x = np.concatenate(segs); return 0.1 * x / np.abs(x).max(), labels
melfb = np.zeros((80, N // 2 + 1)); fb = np.fft.rfftfreq(N, 1 / SR)
for b in range(80):
    lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
    melfb[b] = np.clip(np.minimum((fb - lo) / (mid - lo), (hi - fb) / (hi - mid)), 0, None)
def logmel(x): return np.log(melfb @ np.abs(stft(x)) + 1e-4).T              # (frames, 80)
def frame_labels(labels, nf): lab = np.array(labels); return lab[np.minimum(np.arange(nf) * H, lab.size - 1)]
r = np.random.default_rng(7)
def words(n):                                  # random 3-6 vowel words, no vowel twice in a row
    out = []
    for _ in range(n):
        w = r.choice(list(VOW))
        while len(w) < r.integers(3, 7): w += r.choice([c for c in VOW if c != w[-1]])
        out.append(w)
    return out
train_set = [(w, s) for w in words(150) for s in SPK]
feats, labs, spk_ids, pos = [], [], [], []
for w, s in train_set:
    x, lab = say(w, SPK[s], r); f = logmel(x); fl = frame_labels(lab, len(f)); feats.append(f); labs += list(fl)
    spk_ids += [list(SPK).index(s)] * len(f)
    p = np.zeros(len(f)); start = 0                                    # position inside each vowel, 0 to 1
    for j in range(1, len(f) + 1):
        if j == len(f) or fl[j] != fl[start]: p[start:j] = np.linspace(0, 1, j - start); start = j
    pos += list(p)
feats = np.concatenate(feats); labs = np.array(labs)
# The checker: a classifier that reads the vowel in each frame (a tiny speech recogniser).
from sklearn.linear_model import LogisticRegression
asr = LogisticRegression(max_iter=2000).fit(feats, labs)
def recognise(x):
    seq = asr.predict(logmel(x)); out, run = [], 1
    for j in range(1, len(seq) + 1):
        if j == len(seq) or seq[j] != seq[j - 1]:
            if run >= 3: out.append(seq[j - 1])                         # ignore blips under 48 ms
            run = 1
        else: run += 1
    return ''.join(c for j, c in enumerate(out) if j == 0 or c != out[j - 1])
def edits(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]
# The duration model: average frames per vowel, measured from the training recordings.
runs = {c: [] for c in VOW}; start = 0
for j in range(1, len(labs) + 1):
    if j == len(labs) or labs[j] != labs[start]:
        runs[labs[start]].append(j - start); start = j
dur_model = {c: int(round(np.mean(v))) for c, v in runs.items()}
print('frames per vowel learned from the recordings:', dur_model)
# The acoustic model: vowel + speaker + position inside the vowel -> one 80-band mel frame.
def acoustic_in(v, s, p): return np.concatenate([np.eye(5)[list(VOW).index(v)], np.eye(2)[s], [p]])
Xa = torch.tensor(np.stack([acoustic_in(v, s, p) for v, s, p in zip(labs, spk_ids, pos)]), dtype=torch.float32)
acoustic = nn.Sequential(nn.Linear(8, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 80))
opt = torch.optim.Adam(acoustic.parameters(), 1e-3); Ya = torch.tensor(feats, dtype=torch.float32)
for step in range(2000):
    i = torch.randint(0, len(Xa), (512,)); loss = F.mse_loss(acoustic(Xa[i]), Ya[i]); opt.zero_grad(); loss.backward(); opt.step()
inv = np.linalg.pinv(melfb)
def tts(word, s, speed=1.0, durations=True):
    rows = []
    for v in word:
        n = max(2, round((dur_model[v] if durations else 9) / speed))
        rows += [acoustic_in(v, s, p) for p in np.linspace(0, 1, n)]
    with torch.no_grad(): m = acoustic(torch.tensor(np.stack(rows), dtype=torch.float32)).numpy()
    mag = np.clip(inv @ np.exp(m).T, 0, None); n = (mag.shape[1] - 1) * H
    return griffin_lim(mag, 50, n)
test_words = words(30)
def score(make):
    err = tot = 0; ps, lens = [], []
    for w in test_words:
        for s in range(2):
            x = make(w, s); err += edits(recognise(x), w); tot += len(w)
            ps.append(pitch(x[len(x) // 2 - 800: len(x) // 2 + 800]) / list(SPK.values())[s]); lens.append(len(x) / SR)
    return err / tot, np.median(ps), np.mean(lens)
for name, make in (('real recordings', lambda w, s: say(w, list(SPK.values())[s], r)[0]),
                   ('text to speech', lambda w, s: tts(w, s)),
                   ('TTS, every vowel the same length', lambda w, s: tts(w, s, durations=False)),
                   ('TTS 1.25x faster (shorter durations)', lambda w, s: tts(w, s, speed=1.25)),
                   ('TTS sped up by resampling 1.25x', lambda w, s: signal.resample(tts(w, s), int(len(tts(w, s)) / 1.25)))):
    t0 = time.time(); e, p, l = score(make)
    print(f'{name:<37} vowel error {e:5.1%}, pitch x{p:.2f} of the speaker, {l:.2f} s per word')
for name, fr in (('learned durations', dur_model), ('every vowel 9 frames', {c: 9 for c in VOW})):
    print(f'{name:<21} vowel lengths are off from real speech by {np.mean([abs(fr[c] * H / SR / VLEN[c] - 1) for c in VOW]):.0%} on average')`;
const OUT_TTS = String.raw`frames per vowel learned from the recordings: {'a': 14, 'e': 10, 'i': 7, 'o': 12, 'u': 8}
real recordings                       vowel error  0.0%, pitch x1.00 of the speaker, 0.66 s per word
text to speech                        vowel error  0.0%, pitch x1.00 of the speaker, 0.70 s per word
TTS, every vowel the same length      vowel error  0.0%, pitch x1.00 of the speaker, 0.62 s per word
TTS 1.25x faster (shorter durations)  vowel error  0.0%, pitch x1.00 of the speaker, 0.56 s per word
TTS sped up by resampling 1.25x       vowel error 69.7%, pitch x1.25 of the speaker, 0.56 s per word
learned durations     vowel lengths are off from real speech by 9% on average
every vowel 9 frames  vowel lengths are off from real speech by 23% on average`;
const PY_EVAL = String.raw`# Judging generated audio. People rate it 1 to 5 (MOS, mean opinion score), which is slow and costly,
# so teams also track numbers: intelligibility (a speech recogniser's error rate, as in step 8),
# speaker similarity, and FAD, the Fréchet audio distance (FID from image generation, on audio
# embeddings). Here the embedding is a word's average log-mel frame plus its spread.
def embed(x): f = logmel(x); return np.concatenate([f.mean(0), f.std(0)])
def fad(A, B):
    from scipy.linalg import sqrtm
    A, B = np.stack(A), np.stack(B); ma, mb = A.mean(0), B.mean(0)
    ca, cb = np.cov(A.T) + 1e-6 * np.eye(A.shape[1]), np.cov(B.T) + 1e-6 * np.eye(A.shape[1])
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb - 2 * sqrtm(ca @ cb).real))
def zero_phase(w, s):
    rows = [acoustic_in(v, s, p) for v in w for p in np.linspace(0, 1, dur_model[v])]
    with torch.no_grad(): m = acoustic(torch.tensor(np.stack(rows), dtype=torch.float32)).numpy()
    mag = np.clip(inv @ np.exp(m).T, 0, None); return istft(mag + 0j, (mag.shape[1] - 1) * H)
eval_words = words(40)
sets = {'real, another take': lambda w, s: say(w, list(SPK.values())[s], r)[0],
        'TTS, Griffin-Lim 50': lambda w, s: tts(w, s),
        'TTS, zero phase': zero_phase,
        'TTS, wrong speaker': lambda w, s: tts(w, 1 - s),
        'real + loud hiss': lambda w, s: (lambda x: x + 0.03 * r.standard_normal(x.size))(say(w, list(SPK.values())[s], r)[0])}
ref = [embed(say(w, list(SPK.values())[s], r)[0]) for w in eval_words for s in range(2)]
spk_mean = [np.mean([e for e, (w, s) in zip(ref, [(w, s) for w in eval_words for s in range(2)]) if s == k], 0) for k in range(2)]
for name, make in sets.items():
    t0 = time.time(); xs = [(make(w, s), s) for w in eval_words for s in range(2)]; took = time.time() - t0
    E = [embed(x) for x, _ in xs]
    sim = np.mean([np.corrcoef(e[:80], spk_mean[s][:80])[0, 1] for e, (_, s) in zip(E, xs)])
    rtf = took / sum(len(x) for x, _ in xs) * SR
    speed = f', {rtf:.3f} s of compute per second of audio' if name.startswith('TTS') else ''
    print(f'{name:<19} FAD {fad(ref, E):6.1f}, speaker similarity {sim:.3f}{speed}')`;
const OUT_EVAL = String.raw`real, another take  FAD    0.2, speaker similarity 0.978
TTS, Griffin-Lim 50 FAD   25.5, speaker similarity 0.958, 0.146 s of compute per second of audio
TTS, zero phase     FAD  157.4, speaker similarity 0.742, 0.026 s of compute per second of audio
TTS, wrong speaker  FAD   25.5, speaker similarity 0.673, 0.151 s of compute per second of audio
real + loud hiss    FAD  711.1, speaker similarity -0.209`;
const PY_SPEED = String.raw`# Two production concerns. 1) Streaming: a voice assistant must start speaking fast. The time to
# the first sound matters more than the total time, so models generate and send audio in chunks.
w = 'aeiouaeiou'; t0 = time.time(); full = tts(w, 0); total = time.time() - t0
t0 = time.time(); first = tts(w[:2], 0); first_chunk = time.time() - t0
print(f'"{w}": {len(full) / SR:.2f} s of speech. Wait for all of it: {total * 1000:.0f} ms. '
      f'Make the first 2 vowels first: sound starts after {first_chunk * 1000:.0f} ms')
# 2) Watermarks: voice cloning needs only seconds of someone's voice, so providers hide a faint,
# secret pattern in generated audio that a detector can find later (spread-spectrum style).
key = np.random.default_rng(1234).standard_normal(SR * 3)              # the secret pattern
def mark(x, level=0.0015): return x + level * key[:x.size]
def detect(x):                                                         # z-score of correlation with the key
    k = key[:x.size]; return float(x @ k / (np.linalg.norm(x) * np.linalg.norm(k)) * np.sqrt(x.size))
speech = np.concatenate([tts(w, s) for w in words(4) for s in range(2)])[:SR * 3]
marked = mark(speech)
print(f'watermark loudness: {snr(speech, marked):.0f} dB below the speech (real watermarks shape it to hide under the sound)')
tests = {'no watermark': speech, 'watermarked': marked,
         'watermarked + noise': marked + 0.01 * r.standard_normal(marked.size),
         'watermarked, made quieter 50%': marked * 0.5,
         'watermarked, low-pass 4 kHz': signal.filtfilt(*signal.butter(6, 4000, fs=SR), marked),
         'watermarked, first 1 s only': marked[:SR],
         'watermarked, shifted by 5 samples': np.roll(marked, 5)}
for name, x in tests.items():
    z = detect(x); print(f'{name:<34} z = {z:5.1f}  {"FOUND" if z > 4 else "not found"}')`;
const OUT_SPEED = String.raw`"aeiouaeiou": 1.62 s of speech. Wait for all of it: 241 ms. Make the first 2 vowels first: sound starts after 57 ms
watermark loudness: 26 dB below the speech (real watermarks shape it to hide under the sound)
no watermark                       z =  -1.2  not found
watermarked                        z =  10.1  FOUND
watermarked + noise                z =   9.4  FOUND
watermarked, made quieter 50%      z =  10.1  FOUND
watermarked, low-pass 4 kHz        z =   4.5  FOUND
watermarked, first 1 s only        z =   7.2  FOUND
watermarked, shifted by 5 samples  z =  -0.3  not found`;
const AUD_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. 30 s of mono speech at 24 kHz, 16-bit
sr, bits, sec = 24000, 16, 30
print(f'P1 {sr * sec:,} samples, {sr * bits / 1000:.0f} kbit/s, {sr * sec * bits / 8 / 1e6:.2f} MB')

# P2. an 11 kHz tone recorded at 16 kHz: frequencies fold around multiples of the sample rate
f, fs = 11000, 16000
print(f'P2 it reads as {abs(f - fs * round(f / fs)):,} Hz (anything above {fs // 2:,} Hz folds back)')

# P3. 10 s at 22,050 Hz, FFT size 1024, hop 256, 80 mel bands
sr, n_fft, hop = 22050, 1024, 256
frames = 1 + sr * 10 // hop
print(f'P3 {frames} frames, {n_fft // 2 + 1} FFT bins of {sr / n_fft:.1f} Hz, mel spectrogram {frames} x 80 = {frames * 80:,} numbers')

# P4. a codec at 75 frames/s with 8 codebooks of 1,024 entries; 20 s of audio
hz, books, entries, sec = 75, 8, 1024, 20
b = entries.bit_length() - 1
print(f'P4 {hz * books * b / 1000:.1f} kbit/s, {hz * sec * books:,} tokens; passes: flattened {hz * sec * books:,}, delay pattern {hz * sec + books - 1:,}')

# P5. mu-law (mu = 255) class of the sample 0.1
ln = lambda x: sum(2 * ((x - 1) / (x + 1)) ** (2 * k + 1) / (2 * k + 1) for k in range(200))
y = ln(1 + 255 * 0.1) / ln(256)
print(f'P5 compressed value {y:.3f}, class round((y + 1) / 2 * 255) = {round((y + 1) / 2 * 255)} of 0-255')`;
const AUD_OUT_PRACTICE = String.raw`P1 720,000 samples, 384 kbit/s, 1.44 MB
P2 it reads as 5,000 Hz (anything above 8,000 Hz folds back)
P3 862 frames, 513 FFT bins of 21.5 Hz, mel spectrogram 862 x 80 = 68,960 numbers
P4 6.0 kbit/s, 12,000 tokens; passes: flattened 12,000, delay pattern 1,507
P5 compressed value 0.592, class round((y + 1) / 2 * 255) = 203 of 0-255`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['sound as samples', PY_SAMPLES],
  ['spectrograms and mel bands', PY_SPEC],
  ['vocoders and phase', PY_VOC],
  ['mu-law and dilated convolutions', PY_WAVENET],
  ['a sample-by-sample model', PY_DRIFT],
  ['a residual-quantisation codec', PY_CODEC],
  ['an audio language model', PY_ALM],
  ['text to speech', PY_TTS],
  ['evaluating audio', PY_EVAL],
  ['streaming and watermarks', PY_SPEED],
  ['practice: solutions', AUD_PY_PRACTICE],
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

const AUD_QA = [
  card('1. How is sound stored, and what do sample rate and bit depth mean?', 'Sound is pressure over time, stored as samples: 16,000 numbers per second at 16 kHz. The sample rate must be more than twice the highest frequency (Nyquist): at 16 kHz a 9 kHz tone came back as 7 kHz (aliasing). Bit depth sets the rounding noise: 8-bit gave 44.7 dB signal-to-noise and 16-bit 91.9 dB (step 1). Speech models use 16 or 24 kHz; music 44.1 or 48 kHz.'),
  card('2. What is a mel spectrogram, and why do models use it?', 'Cut the sound into short overlapping windows, take the FFT of each, keep the magnitudes, and pool the frequencies into about 80 bands spaced like human hearing (narrow at low pitch, wide at high pitch). 10 s becomes 625 × 80 = 50,000 numbers instead of 160,000 samples, and it shows pitch and vowels clearly. The window length trades frequency detail against time detail (step 2).'),
  card('3. What does a vocoder do, and why is it needed?', 'A spectrogram keeps magnitudes and drops phase, so it cannot be played directly. A vocoder turns it back into a waveform. Zero phase gave a spectrogram error of 0.926; Griffin-Lim, which guesses and repairs the phase, got 0.107 after 50 rounds and 0.040 after 200 but takes time (step 3). Neural vocoders such as HiFi-GAN or Vocos do it in one fast pass with better quality.'),
  card('4. How did WaveNet generate audio, and why was it slow?', 'It predicts each sample as one of 256 mu-law classes from the samples before it, using dilated causal convolutions so 30 layers see 3,070 samples (192 ms). Mu-law keeps quiet sounds clear: 29.9 dB vs 0.5 dB for plain 8-bit at low volume (step 4). It needs one pass per sample, 160,000 passes for 10 s, so it was far slower than real time at first.'),
  card('5. Why does sample-by-sample generation drift, and how is it fixed?', 'Each prediction feeds the next, so small errors build up and the model forgets the pitch: with no conditioning only 4 of 8 notes stayed on pitch after 0.25 s. Telling the model which note to play kept 6 of 8 on pitch (step 5). In practice the model is conditioned on a mel spectrogram or on text, which is what a neural vocoder does.'),
  card('6. What is a neural audio codec, and what is residual vector quantisation?', 'A codec (SoundStream, EnCodec, Mimi, DAC) encodes audio into a few frames per second, and RVQ turns each frame into tokens: codebook 1 picks the nearest stored vector, codebook 2 encodes the leftover, and so on. More codebooks mean higher quality and bitrate: 13.9 dB with one, 30.2 dB with eight (step 6). EnCodec at 6 kbit/s uses 75 frames/s × 8 codebooks = 600 tokens per second.'),
  card('7. How do audio language models such as MusicGen or VALL-E work?', 'They train a transformer on codec tokens, exactly like an LLM on text, conditioned on text or a short voice prompt, then decode the tokens with the codec. Several tokens per frame need an order: flattening 30 s takes 18,000 passes, the delay pattern 2,257. Delay predicts token 2 of a frame after token 1 is known; here that cut token 2’s loss from 4.45 to 3.56 bits and kept 6 of 8 notes on pitch vs 4 (step 7).'),
  card('8. Walk through a text-to-speech pipeline.', 'Text → phonemes (a pronunciation dictionary or model) → a duration for each phoneme → an acoustic model makes mel frames, conditioned on the speaker → a vocoder makes the waveform. Here every step was trained or measured: 0% vowel errors, pitch matching the speaker, and learned durations within 9% of real speech vs 23% for one fixed length (step 8). Speeding up through durations kept the pitch; resampling raised it 1.25× and the vowel error jumped to 69.7%.'),
  card('9. How do you evaluate generated speech or music?', 'Listening tests give MOS (1–5), the gold standard but slow. Numbers to track: intelligibility as a speech recogniser’s word error rate, speaker similarity between embeddings, FAD (Fréchet audio distance, like FID) for overall quality, and the real-time factor. Each misses something: swapping the speakers left FAD unchanged at 25.5 but dropped speaker similarity from 0.958 to 0.673 (step 9).'),
  card('10. What matters when you ship voice generation?', 'Latency and safety. Users wait for the first sound, so stream in chunks: the first 2 vowels were ready in 57 ms vs 241 ms for the whole phrase (step 10). Voice cloning needs only seconds of audio, so require consent, block impersonation, and watermark output; the toy watermark survived noise, volume change and a low-pass filter but not a 5-sample shift, which real watermarks are trained to survive.'),
];

const AUD_PRACTICE_CARDS = [
  card('P1. Audio size', 'Thirty seconds of mono speech at 24 kHz and 16 bits. How many samples, how many kbit/s, and how many megabytes?'),
  card('P2. Aliasing', 'An 11 kHz tone is recorded at 16 kHz. At what frequency does it show up, and why?'),
  card('P3. Spectrogram size', 'Ten seconds at 22,050 Hz with FFT size 1,024 and hop 256. How many frames and FFT bins, how wide is each bin, and how many numbers in an 80-band mel spectrogram?'),
  card('P4. Codec tokens', 'A codec makes 75 frames per second with 8 codebooks of 1,024 entries. What is the bitrate, how many tokens are in 20 s, and how many model passes do flattening and the delay pattern need?'),
  card('P5. Mu-law by hand', 'With μ = 255, y = ln(1 + μ|x|) / ln(1 + μ) and the class is round((y + 1) / 2 × 255). Which class does the sample 0.1 get?'),
  card('Say it out loud', 'In one minute: “Walk me through how a modern text-to-speech or voice-cloning system turns text into audio, and how you would evaluate it.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '09-audio-generation',
  code,
  factsTitle: 'Audio generation',
  factsFoot: 'Audio is long: 16,000 or more samples per second. Generators therefore work on smaller forms (mel spectrograms or codec tokens) and hand the last step to a vocoder or codec decoder. Text-to-speech adds durations and a speaker; audio language models add codec tokens and an order for them. Judge output by listening, intelligibility, speaker similarity, FAD and speed.',
  steps: [
  {
    label: 'Samples',
    title: 'Sound is a long list of numbers',
    kind: 'Concept',
    body: [
      'Sound is air pressure going up and down. A microphone measures it many times per second, and each measurement is a <strong>sample</strong>. At a <strong>sample rate</strong> of 16 kHz, one second is <strong>16,000 numbers</strong> and ten seconds 160,000. CD music is 44,100 samples per second on 2 channels.',
      'The <strong>Nyquist</strong> rule: a sample rate can only hold frequencies below half of it. At 16 kHz, a 9 kHz tone came back as <strong>7 kHz</strong> and a 12 kHz tone as 4 kHz. This folding is called <strong>aliasing</strong>, so audio is filtered before it is sampled.',
      '<strong>Bit depth</strong> is how finely each sample is rounded. Rounding adds noise: 8-bit samples gave 44.7 dB signal-to-noise and 16-bit samples <strong>91.9 dB</strong> (every 6 dB is about one bit). For a generator, the hard part is length: a text model makes a few tokens per second, an audio model must account for thousands of samples.',
    ],
    example: { title: 'Common sample rates', steps: [
      '8 kHz: phone calls.',
      '16 kHz: speech recognition and many speech models.',
      '24 kHz: modern text-to-speech and codecs.',
      '44.1 or 48 kHz: music and video.',
    ] },
    note: { title: 'In AI', text: 'Resample every file to the rate your model expects before training or inference (librosa.load(path, sr=16000) or torchaudio.functional.resample). A rate mismatch is a classic silent bug: the audio plays at the wrong speed and pitch.' },
    plain: [
      { term: 'sample rate', means: 'How many measurements are taken per second.', everyday: 'Frames per second in a video.', ai: 'sr = 16000.' },
      { term: 'aliasing', means: 'Frequencies above half the sample rate showing up as wrong lower ones.', everyday: 'Car wheels that seem to spin backwards on film.', ai: 'Why audio is low-pass filtered first.' },
    ],
    lines: part(1),
    facts: [
      { label: '1 s at 16 kHz', value: '16,000 samples' },
      { label: '9 kHz at 16 kHz', value: 'reads as 7 kHz', hot: true },
      { label: '8-bit', value: '44.7 dB' },
      { label: '16-bit', value: '91.9 dB' },
    ],
    view: () => row(
      table({ title: 'tones sampled at 16 kHz', cols: ['reads as'],
        rows: [['3,000 Hz'], ['7,000 Hz'], ['7,000 Hz'], ['4,000 Hz']], lead: (i) => ['3,000 Hz tone', '7,000 Hz tone', '9,000 Hz tone', '12,000 Hz tone'][i], rowTone: (i) => (i >= 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_SAMPLES, 'python', 'samples.py'), output(OUT_SAMPLES, { title: 'Output', tone: (i) => (i === 6 || i === 7 ? 'drop' : i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Spectrogram',
    title: 'Spectrograms and mel bands: what models actually look at',
    kind: 'Step',
    body: [
      'A <strong>spectrogram</strong> cuts the sound into short overlapping windows and takes the FFT (Fourier transform) of each one. The result is a picture: time across, frequency up, loudness as brightness. Vowels, pitch and drum hits are easy to see in it.',
      'The window length is a trade-off. A 16 ms window could not separate two notes 30 Hz apart (one peak) but placed a click within 16 ms. A 256 ms window separated the notes but smeared the click over <strong>128 ms</strong>. Speech models use about 25–64 ms windows.',
      'A <strong>mel spectrogram</strong> pools the frequencies into about 80 bands spaced like human hearing: the first band here is 45 Hz wide, the last 525 Hz. Ten seconds become 625 frames × 80 = <strong>50,000 numbers</strong> instead of 160,000 samples, which is why most speech models predict mel frames.',
    ],
    example: { title: 'Typical speech settings', steps: [
      'FFT size 1,024 samples (64 ms at 16 kHz).',
      'Hop 256 samples: 62.5 frames per second.',
      '80 mel bands, then the log of each value.',
      'The same frames feed speech recognisers.',
    ] },
    note: { title: 'Interview tip', text: 'Say why the log: loudness is heard on a log scale, and the log keeps quiet and loud parts in a range a network handles well. Most pipelines use log-mel features with an FFT size of 1,024 and a hop of 256 (or 400 and 160 for Whisper).' },
    plain: [
      { term: 'FFT', means: 'A fast way to find which frequencies a chunk of sound contains.', everyday: 'Hearing which notes are in a chord.', ai: 'np.fft.rfft, torch.stft.' },
      { term: 'mel scale', means: 'A pitch scale spaced the way people hear: fine at low pitch, coarse at high.', everyday: 'Piano keys, closer together in hertz at the bottom.', ai: 'n_mels=80.' },
    ],
    lines: part(2),
    facts: [
      { label: '16 ms window', value: '1 peak for 2 notes' },
      { label: '256 ms window', value: 'click over 128 ms' },
      { label: 'Mel bands', value: '45 → 525 Hz wide' },
      { label: '10 s as log-mel', value: '50,000 numbers', hot: true },
    ],
    view: () => row(
      table({ title: 'two notes 30 Hz apart, and one click', cols: ['notes seen', 'click spread'],
        rows: [['1', '16 ms'], ['2', '32 ms'], ['2', '128 ms']], lead: (i) => ['16 ms window', '64 ms window', '256 ms window'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SPEC, 'python', 'spectrogram.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 1 || i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Vocoder',
    title: 'Vocoders: getting sound back from a spectrogram',
    kind: 'Step',
    body: [
      'A spectrogram keeps how loud each frequency is (the <strong>magnitude</strong>) and drops where each wave is in its cycle (the <strong>phase</strong>). With the true phase, the sound comes back exactly. A generator only makes magnitudes, so something must invent the phase. That is the <strong>vocoder</strong>.',
      'Measured as the gap between the wanted spectrogram and that of the sound made: zero phase gave <strong>0.926</strong> (a harsh buzz) and random phase 0.660. <strong>Griffin-Lim</strong> guesses a phase and repairs it again and again: 0.227 after 10 rounds, 0.107 after 50 and 0.040 after 200, at 0.48 s of work per second of audio.',
      'Modern systems use a <strong>neural vocoder</strong>: a network trained on real speech that turns mel frames into a waveform in one pass. HiFi-GAN (a GAN, 09 Image Generation) and Vocos are common; it is the last stage of nearly every TTS system.',
    ],
    example: { title: 'Vocoders over time', steps: [
      'Griffin-Lim (1984): no training, slow, metallic.',
      'WaveNet vocoder (2017): best quality, very slow.',
      'HiFi-GAN (2020): one fast pass, near real.',
      'Codec decoders: tokens to sound (step 6).',
    ] },
    note: { title: 'In AI', text: 'A TTS model and its vocoder must agree on the mel settings (sample rate, FFT size, hop, number of bands). Feeding a vocoder mel frames made with other settings is a common reason for buzzy output.' },
    plain: [
      { term: 'phase', means: 'Where each wave is in its up-and-down cycle at each moment.', everyday: 'Two swings moving at the same speed but not together.', ai: 'The angle of the STFT.' },
      { term: 'vocoder', means: 'Anything that turns a spectrogram (or tokens) into a waveform.', everyday: 'A printer for sound.', ai: 'HiFi-GAN, Vocos.' },
    ],
    lines: part(3),
    facts: [
      { label: 'True phase', value: 'exact' },
      { label: 'Zero phase', value: '0.926', hot: true },
      { label: 'Griffin-Lim 50', value: '0.107' },
      { label: 'Griffin-Lim 200', value: '0.040, 0.48 s' },
    ],
    view: () => row(
      table({ title: 'spectrogram error of the sound made (0 = perfect)', cols: ['error'],
        rows: [['0.000'], ['0.926'], ['0.660'], ['0.227'], ['0.107'], ['0.040']], lead: (i) => ['true phase', 'zero phase', 'random phase', 'Griffin-Lim 10', 'Griffin-Lim 50', 'Griffin-Lim 200'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 5 ? 'keep' : '') }),
      col(codeBox(PY_VOC, 'python', 'vocoder.py'), output(OUT_VOC, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'WaveNet',
    title: 'Sample by sample: mu-law classes and dilated convolutions',
    kind: 'Step',
    body: [
      '<strong>WaveNet</strong> (2016) made audio the way an LLM makes text: predict the next sample from all the samples before it, pick one, repeat. Each sample is one of <strong>256 classes</strong>, so the output is a softmax, just like next-token prediction.',
      'The 256 levels use <strong>mu-law</strong>, which spaces them finely near silence and coarsely for loud sounds, as phone systems do. At a quiet level, plain 8-bit rounding kept 0.5 dB of signal-to-noise; mu-law kept <strong>29.9 dB</strong>. At full volume the two were close (40.7 vs 38.2 dB).',
      'To see far back, WaveNet stacks <strong>dilated causal convolutions</strong>: each layer looks only at the past and skips twice as far as the one below, so 30 layers see 3,070 samples (192 ms). The cost is speed: one pass per sample is <strong>160,000 passes in a row</strong> for 10 s.',
    ],
    example: { title: 'Mu-law classes (silence = 128)', steps: [
      '0.001 → 133',
      '0.01 → 157',
      '0.1 → 203',
      '0.5 → 239',
    ] },
    note: { title: 'Interview tip', text: '“Causal” means a layer never sees future samples, the audio version of the attention mask in GPT (08 GPT Architecture). Training is parallel because all true samples are known; generation is sequential.' },
    plain: [
      { term: 'mu-law', means: 'A curve that gives quiet sounds more of the available levels.', everyday: 'A ruler with finer marks near zero.', ai: '256-class targets.' },
      { term: 'dilated convolution', means: 'A convolution that skips inputs to see further back.', everyday: 'Reading every 2nd, then every 4th page to skim a book.', ai: 'dilation=2**i.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Quiet, plain 8-bit', value: '0.5 dB' },
      { label: 'Quiet, mu-law 8-bit', value: '29.9 dB', hot: true },
      { label: '30 dilated layers', value: '3,070 samples' },
      { label: '10 s', value: '160,000 passes' },
    ],
    view: () => row(
      table({ title: 'signal-to-noise with 256 levels', cols: ['plain 8-bit', 'mu-law 8-bit'],
        rows: [['40.7 dB', '38.2 dB'], ['20.7 dB', '36.6 dB'], ['0.5 dB', '29.9 dB']], lead: (i) => ['loud (0.5)', 'medium (0.05)', 'quiet (0.005)'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_WAVENET, 'python', 'mu_law.py'), output(OUT_WAVENET, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 7 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Drift',
    title: 'Train a sample-by-sample model: it drifts unless conditioned',
    kind: 'Step',
    body: [
      'A tiny model learned to predict the next mu-law class from the last 128 samples, trained on half-second notes of the C major scale. Its loss fell to <strong>2.79 bits per sample</strong> against 8 bits for guessing, so it learned the shape of the waves.',
      'Generating is harder than predicting. Seeded with 8 ms of a note and left alone for 0.25 s, only <strong>4 of 8</strong> notes ended on their pitch: 330 Hz drifted to 296 Hz and 392 Hz to 302 Hz. Each sample is built on the model’s own earlier guesses, so small errors add up, the same exposure problem as long text generation.',
      'Telling the model which note to play kept <strong>6 of 8</strong> on pitch. This is the real use of sample-level models: a <strong>vocoder conditioned on mel frames</strong>, which tell it at every moment what the sound should be. Speed was the other problem: about 0.5 s of compute for 0.25 s of sound, even this small.',
    ],
    example: { title: 'Why it drifts', steps: [
      'Training: the context is always real audio.',
      'Generating: the context is its own output.',
      'A slightly wrong period changes the next guess.',
      'Conditioning re-anchors every step.',
    ] },
    note: { title: 'In AI', text: 'Low temperature (0.7 here) keeps sample-level output clean; temperature 1 adds hiss. WaveRNN and LPCNet later made sample-level vocoders fast enough for phones before GAN vocoders took over.' },
    plain: [
      { term: 'conditioning', means: 'Extra input that tells a generator what to make.', everyday: 'A sheet of music for a player.', ai: 'Mel frames, text, speaker.' },
      { term: 'exposure bias', means: 'Trained on real inputs, generating on its own outputs.', everyday: 'Practising with a coach, then playing alone.', ai: 'Why errors compound.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Next-sample loss', value: '2.79 of 8 bits' },
      { label: 'No note given', value: '4 of 8 on pitch' },
      { label: 'Told the note', value: '6 of 8 on pitch', hot: true },
      { label: 'Speed', value: '~0.5 s per 0.25 s' },
    ],
    view: () => row(
      table({ title: '8 notes, pitch after 0.25 s of generating', cols: ['on pitch', 'loss'],
        rows: [['4 of 8', '2.79 bits'], ['6 of 8', '2.89 bits']], lead: (i) => ['no note given', 'told the note'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_DRIFT, 'python', 'sample_model.py'), output(OUT_DRIFT, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Codec',
    title: 'Neural audio codecs: sound as a few tokens per frame',
    kind: 'Step',
    body: [
      'A <strong>neural audio codec</strong> (SoundStream, EnCodec, DAC, Mimi) is an autoencoder for sound: an encoder turns audio into a short sequence of frames, each frame becomes tokens, and a decoder turns tokens back into sound. It is the audio version of image tokens (09 Image Generation).',
      'The tokens come from <strong>residual vector quantisation (RVQ)</strong>. Codebook 1 replaces the frame with the nearest of 256 stored vectors; codebook 2 encodes what is left over; and so on. Here, with 2 ms frames, quality rose with each codebook: <strong>13.9 dB</strong> with one, 18.9 with two, 30.2 with eight, at 4 kbit/s per codebook.',
      'Real codecs learn the encoder and decoder too and use far fewer frames. <strong>EnCodec</strong> at 6 kbit/s is 75 frames per second × 8 codebooks = <strong>600 tokens per second</strong>; Mimi, built for live speech, uses 12.5 frames per second (100 tokens). Fewer tokens make the model that writes them faster.',
    ],
    example: { title: 'Why residual quantisation', steps: [
      'One codebook of 2^80 entries is impossible.',
      '8 codebooks of 1,024 entries are easy.',
      'Early codebooks hold the main sound.',
      'Drop the last ones to lower the bitrate.',
    ] },
    note: { title: 'In AI', text: 'EnCodec (Meta) and DAC (Descript) are open source; Mimi comes from Kyutai’s Moshi. Training on random numbers of codebooks lets one codec serve many bitrates, such as 1.5, 3, 6, 12 and 24 kbit/s for EnCodec.' },
    plain: [
      { term: 'codebook', means: 'A stored list of vectors; a token is the index of one of them.', everyday: 'A paint chart: say “colour 42” instead of the mix.', ai: 'nn.Embedding of size 1,024.' },
      { term: 'bitrate', means: 'Bits needed per second of audio.', everyday: 'Data used by a voice call.', ai: 'frames/s × codebooks × bits.' },
    ],
    lines: part(6),
    facts: [
      { label: '1 codebook', value: '13.9 dB, 4 kbit/s' },
      { label: '8 codebooks', value: '30.2 dB, 32 kbit/s', hot: true },
      { label: 'EnCodec 6 kbit/s', value: '600 tokens/s' },
      { label: 'Mimi', value: '100 tokens/s' },
    ],
    view: () => row(
      table({ title: 'residual quantisation of held-out notes', cols: ['kbit/s', 'signal-to-noise'],
        rows: [['4', '13.9 dB'], ['8', '18.9 dB'], ['16', '24.5 dB'], ['32', '30.2 dB']], lead: (i) => ['1 codebook', '2 codebooks', '4 codebooks', '8 codebooks'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_CODEC, 'python', 'rvq_codec.py'), output(OUT_CODEC, { title: 'Output', tone: (i) => (i === 3 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Audio LM',
    title: 'Audio language models: an LLM over codec tokens',
    kind: 'Step',
    body: [
      'With a codec, audio generation becomes next-token prediction. <strong>AudioLM</strong>, <strong>MusicGen</strong>, <strong>VALL-E</strong> and speech-to-speech models such as Moshi train a transformer on codec tokens, conditioned on text, a melody or a few seconds of a voice, then decode the tokens with the codec.',
      'Each frame has several tokens, so they need an order. For 30 s of music (8 codebooks): one token at a time takes <strong>18,000 passes</strong>; all 8 at once takes 2,250 but they are chosen without seeing each other; the <strong>delay pattern</strong> (MusicGen) shifts codebook k by k steps, so it takes 2,257 passes and each token comes after the coarser token of its own frame.',
      'A small model on the 2-codebook codec showed the gain. With the delay pattern, token 2’s held-out loss fell from 4.45 to <strong>3.56 bits</strong> and <strong>6 of 8</strong> notes stayed on pitch vs 4. Both needed 125 passes for 0.25 s, against 4,000 for the sample-by-sample model.',
    ],
    example: { title: 'The delay pattern, 3 codebooks', steps: [
      'Pass 1: frame 1 token 1.',
      'Pass 2: frame 2 token 1, frame 1 token 2.',
      'Pass 3: frame 3 token 1, frame 2 token 2, frame 1 token 3.',
      'Each token sees the coarser tokens of its frame.',
    ] },
    note: { title: 'Interview tip', text: 'VALL-E clones a voice from a 3-second prompt by treating it as the start of the token sequence, the audio version of in-context learning (08 Prompt Engineering). It is also why consent and watermarking matter (step 10).' },
    plain: [
      { term: 'audio language model', means: 'A transformer that predicts the next audio token.', everyday: 'Autocomplete for sound.', ai: 'MusicGen, VALL-E.' },
      { term: 'delay pattern', means: 'Shifting each codebook by one more step so fine tokens follow coarse ones.', everyday: 'Sketch first, then shade, a little behind.', ai: 'T + K − 1 passes.' },
    ],
    lines: part(7),
    facts: [
      { label: '30 s, flattened', value: '18,000 passes' },
      { label: '30 s, delay', value: '2,257 passes', hot: true },
      { label: 'Token 2 loss', value: '4.45 → 3.56 bits' },
      { label: 'On pitch', value: '4 → 6 of 8' },
    ],
    view: () => row(
      table({ title: '2-codebook token model, 8 held-out notes', cols: ['token 2 loss', 'on pitch'],
        rows: [['4.45 bits', '4 of 8'], ['3.56 bits', '6 of 8']], lead: (i) => ['all tokens at once', 'delay pattern'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_ALM, 'python', 'audio_lm.py'), output(OUT_ALM, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'TTS',
    title: 'Text to speech: phonemes, durations, mel frames, vocoder',
    kind: 'Step',
    body: [
      'The classic <strong>TTS pipeline</strong>: text → <strong>phonemes</strong> → a <strong>duration</strong> for each → an <strong>acoustic model</strong> makes mel frames for a chosen speaker → a <strong>vocoder</strong> makes sound. Here the language has five vowels, each a buzz at the speaker’s pitch shaped by two measured mouth resonances (formants), spoken by a low and a high voice.',
      'Every stage was learned from 300 recordings: durations as average frames per vowel, the acoustic model as a small network, and a small recogniser checked the result. The TTS output had <strong>0% vowel errors</strong> and the speaker’s pitch. Learned durations were within 9% of real speech; one fixed length was off by 23%, which sounds robotic even when every vowel is right.',
      'Speed shows why durations are separate. Shortening the durations made speech 1.25× faster with the <strong>same pitch</strong>. Playing the same audio faster raised pitch 1.25× and the formants with it, and vowel errors jumped to <strong>69.7%</strong>.',
    ],
    example: { title: 'Real systems by stage', steps: [
      'Phonemes: a dictionary or a grapheme-to-phoneme model.',
      'Durations and mel: FastSpeech 2, VITS, Tacotron 2.',
      'Speaker: an embedding from a short sample.',
      'Vocoder: HiFi-GAN; newer models emit codec tokens.',
    ] },
    note: { title: 'In AI', text: 'Hosted TTS APIs take text, a voice id and options such as speed and format, and stream audio back. Open models (Piper, Coqui XTTS, Kokoro) run locally. SSML or plain-text hints control pauses and pronunciation of names.' },
    plain: [
      { term: 'phoneme', means: 'One sound unit of a language.', everyday: 'The “sh” in “ship”.', ai: 'The TTS input after text normalisation.' },
      { term: 'formant', means: 'A resonance of the mouth and throat that makes a vowel sound like itself.', everyday: 'Why “ee” and “oo” differ at the same pitch.', ai: 'Peaks in the mel frame.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Vowel errors', value: '0.0%', hot: true },
      { label: 'Durations', value: '9% vs 23% off' },
      { label: 'Faster by durations', value: 'same pitch' },
      { label: 'Faster by resampling', value: '69.7% errors' },
    ],
    view: () => row(
      table({ title: '60 test words, checked by a small recogniser', cols: ['vowel error', 'pitch'],
        rows: [['0.0%', '×1.00'], ['0.0%', '×1.00'], ['0.0%', '×1.00'], ['0.0%', '×1.00'], ['69.7%', '×1.25']], lead: (i) => ['real recordings', 'text to speech', 'one fixed length', '1.25× by durations', '1.25× by resampling'][i], rowTone: (i) => (i === 4 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_TTS, 'python', 'tts_pipeline.py'), output(OUT_TTS, { title: 'Output', tone: (i) => (i === 2 || i === 4 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Evaluate',
    title: 'Evaluating audio: listening, error rate, speaker match, FAD',
    kind: 'Step',
    body: [
      'The gold standard is people listening: the <strong>MOS</strong> (mean opinion score, 1–5) or side-by-side preference tests. They are slow and costly, so teams track numbers between rounds, and each number sees only one thing.',
      '<strong>FAD</strong> (Fréchet audio distance, FID for audio) compares the spread of embeddings of real and generated sets: another real take scored 0.2, Griffin-Lim TTS <strong>25.5</strong>, zero-phase TTS 157.4 and real speech with loud hiss 711.1. <strong>Speaker similarity</strong> compares each clip with the target voice: 0.958 for the TTS.',
      'Swap the speakers and FAD stays at <strong>25.5</strong>, because the set as a whole still sounds the same, but speaker similarity drops to <strong>0.673</strong>. Intelligibility (a recogniser’s error rate, step 8) and the <strong>real-time factor</strong> (0.146 s of compute per second of audio here) complete the picture.',
    ],
    example: { title: 'A TTS scorecard', steps: [
      'Intelligibility: word error rate by Whisper or similar.',
      'Speaker similarity: cosine of speaker embeddings.',
      'Quality: MOS, or a predicted MOS such as UTMOS.',
      'Speed: real-time factor and time to first audio.',
    ] },
    note: { title: 'Interview tip', text: 'When asked “how do you evaluate a TTS or music model?”, name a human test plus at least three numbers, and say what each misses. A set-level score like FAD cannot see a wrong voice on one clip; a per-clip score cannot see a lack of variety.' },
    plain: [
      { term: 'MOS', means: 'The average 1–5 rating that listeners give.', everyday: 'Star ratings.', ai: 'The headline TTS metric.' },
      { term: 'real-time factor', means: 'Compute time divided by audio length; under 1 keeps up.', everyday: 'A printer faster than you can read.', ai: 'RTF 0.146.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Real, another take', value: 'FAD 0.2' },
      { label: 'TTS', value: 'FAD 25.5, similarity 0.958' },
      { label: 'Wrong speaker', value: 'FAD 25.5, similarity 0.673', hot: true },
      { label: 'Real-time factor', value: '0.146' },
    ],
    view: () => row(
      table({ title: '80 clips each, against real recordings', cols: ['FAD', 'speaker similarity'],
        rows: [['0.2', '0.978'], ['25.5', '0.958'], ['157.4', '0.742'], ['25.5', '0.673'], ['711.1', '−0.209']], lead: (i) => ['real, another take', 'TTS', 'TTS, zero phase', 'TTS, wrong speaker', 'real + loud hiss'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'evaluate_audio.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Ship',
    title: 'Shipping voice: stream the first sound fast, and mark what you make',
    kind: 'Step',
    body: [
      'A voice assistant is judged by <strong>time to first sound</strong>, not total time. Making the whole 1.62 s phrase took 241 ms; making the first two vowels and playing them while the rest is made started sound after <strong>57 ms</strong>. Real systems stream text from the LLM into TTS in chunks and send audio as it is made.',
      'Voice cloning needs only seconds of someone’s voice, so providers require <strong>consent</strong>, block cloning of public figures, and add a <strong>watermark</strong>: a faint secret pattern that a detector finds later. The toy watermark, 26 dB below the speech, gave a detector score of <strong>z = 10.1</strong> vs −1.2 for clean speech.',
      'It survived added noise (9.4), a volume change (10.1), a 4 kHz low-pass filter (4.5) and cutting to 1 s (7.2), but a <strong>5-sample shift</strong> erased it (−0.3). Learned watermarks such as AudioSeal are trained to survive shifts, compression and editing, and some also mark which part of a clip was generated.',
    ],
    example: { title: 'Checklist for a voice feature', steps: [
      'Stream: first audio within a few hundred ms.',
      'Consent and a record of whose voice it is.',
      'Watermark output; log what was generated.',
      'Disclose that the voice is AI-generated.',
    ] },
    note: { title: 'In AI', text: 'For a phone or voice agent, budget latency end to end: speech recognition, the LLM’s first tokens, then TTS’s first chunk. Speech-to-speech models such as Moshi or realtime APIs cut the hand-offs by working on audio tokens directly.' },
    plain: [
      { term: 'streaming', means: 'Sending output in pieces as it is made.', everyday: 'A video that starts before it has fully downloaded.', ai: 'Chunked TTS.' },
      { term: 'watermark', means: 'A hidden pattern that marks content as generated.', everyday: 'The faint mark on a banknote.', ai: 'AudioSeal, SynthID.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Whole phrase', value: '241 ms' },
      { label: 'First sound', value: '57 ms', hot: true },
      { label: 'Watermark found', value: 'z = 10.1' },
      { label: 'Shifted 5 samples', value: 'z = −0.3' },
    ],
    view: () => row(
      col(
        table({ title: 'watermark detector score (found above 4)', cols: ['z'],
          rows: [['−1.2'], ['10.1'], ['9.4'], ['10.1'], ['4.5'], ['7.2'], ['−0.3']], lead: (i) => ['no watermark', 'watermarked', '+ noise', 'quieter 50%', 'low-pass 4 kHz', 'first 1 s only', 'shifted 5 samples'][i], rowTone: (i) => (i === 6 ? 'drop' : i === 1 ? 'keep' : '') }),
        callout('Audio is too long to generate sample by sample, so every modern system makes a smaller form (mel frames or codec tokens) and lets a vocoder or codec decoder finish. Judge the result by listening, intelligibility, speaker match, FAD and time to first sound.', 'hot'),
      ),
      col(codeBox(PY_SPEED, 'python', 'stream_and_watermark.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'keep' : i === 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about audio generation',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 6, 7 and 8 come up most: what a vocoder does, codecs and residual quantisation, how audio language models order their tokens, and the TTS pipeline. Be ready to draw text → phonemes → durations → mel → vocoder, and the codec-token alternative.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to product choices: which TTS API or open model you would use, how you would stream it for low latency, how you would test intelligibility and speaker match, and how you would handle consent and watermarking.' },
    view: () => row(col(...AUD_QA.slice(0, 5)), col(...AUD_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is audio size; 2 is aliasing; 3 is spectrogram size; 4 is codec tokens and passes; 5 is mu-law by hand.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Record yourself saying ten short sentences, or use a public speech set such as LJSpeech. Compute log-mel spectrograms, rebuild the audio with Griffin-Lim at 10, 50 and 200 rounds, then run an open neural vocoder or codec (EnCodec at 1.5, 6 and 24 kbit/s) and compare by ear and by spectrogram error.' },
    lines: part(11),
    view: () => row(
      col(...AUD_PRACTICE_CARDS),
      col(
        codeBox(AUD_PY_PRACTICE, 'python', 'practice.py'),
        output(AUD_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
