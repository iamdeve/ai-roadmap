// 01 · Probability & Statistics: chance, combining dice, mean and spread,
// the bell curve, the law of large numbers, correlation, Bayes' rule, a
// confidence intervals, p-values and A/B tests, a model's next-word
// distribution, cross-entropy, then ten interview questions and five practice
// exercises.
//
// Drawn as flat 2D diagrams: distributions are real bar charts on a
// coordinate plane, every number is shown in a table, and each step has code
// with its output. Every output below was printed by Python 3.11 with
// NumPy 1.25 (run, not typed); the A/B test step and the practice ran with
// NumPy 2.5.5 and SciPy 1.18.1 on Python 3.13.
//
// Added in December 2026 after a math gap check: the common distributions
// (Bernoulli, binomial, Poisson, uniform, categorical, normal, z-scores);
// entropy, KL divergence, MLE and MAP, perplexity and the bootstrap; 3
// interview questions and practice 6 to 8, run with NumPy 2.5.5 and SciPy
// 1.18.1 on Python 3.13.

import { span } from '../lines';
import type { Lesson } from '../types';
import { bar, callout, code as codeBox, col, dots, fn, output, plane, row, table } from '../views';
import type { Tone } from '../views';

// ---------------------------------------------------------------- practice solutions (ran with Python 3.13, NumPy 2.5.5)
const PY_PRACTICE = `import numpy as np

# P1. expected value: pay 4 to roll a die, win the number rolled
roll = np.arange(1, 7)
print("P1 expected win", roll.mean(), "expected profit", roll.mean() - 4)

# P2. Bayes: 1% are sick, the test finds 99% of them, but flags 5% of healthy people
sick, sens, false_pos = 0.01, 0.99, 0.05
p_pos = sick * sens + (1 - sick) * false_pos
print("P2 P(sick | positive)", round(sick * sens / p_pos, 3))

# P3. an LLM solves a task 60% of the time: chance of at least one success in k tries (pass@k)
for k in [1, 3, 5]:
    print("P3 pass@" + str(k), round(1 - 0.4**k, 3))

# P4. central limit theorem: averages of a skewed distribution
rng = np.random.default_rng(0)
waits = rng.exponential(scale=2.0, size=(100_000, 100))   # skewed, std 2
for n in [1, 25, 100]:
    means = waits[:, :n].mean(axis=1)
    print("P4 n", n, "std of the mean", round(means.std(), 3), "rule 2/sqrt(n)", round(2 / np.sqrt(n), 3))

# P5. how sure is an eval score? 95% interval for accuracy
for right, n in [(85, 100), (850, 1000)]:
    acc = right / n
    half = 1.96 * np.sqrt(acc * (1 - acc) / n)
    print("P5", right, "of", n, "->", acc, "+/-", round(half, 3))

# P6. Binomial: exactly 2 heads in 5 fair flips; Poisson: no tickets in an hour when the mean is 2
from math import comb, exp
print("P6", comb(5, 2) / 2 ** 5, round(exp(-2), 4))

# P7. KL(P || Q) for P = [0.5, 0.5], Q = [0.9, 0.1], in nats
P, Q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
print("P7", round(float((P * np.log(P / Q)).sum()), 4))

# P8. a model's average cross-entropy is 2.0 nats per token: its perplexity
print("P8", round(float(np.exp(2.0)), 2))`;
const OUT_PRACTICE = `P1 expected win 3.5 expected profit -0.5
P2 P(sick | positive) 0.167
P3 pass@1 0.6
P3 pass@3 0.936
P3 pass@5 0.99
P4 n 1 std of the mean 1.999 rule 2/sqrt(n) 2.0
P4 n 25 std of the mean 0.4 rule 2/sqrt(n) 0.4
P4 n 100 std of the mean 0.201 rule 2/sqrt(n) 0.2
P5 85 of 100 -> 0.85 +/- 0.07
P5 850 of 1000 -> 0.85 +/- 0.022
P6 0.3125 0.1353
P7 0.5108
P8 7.39`;

// ---------------------------------------------------------------- code panel
const code = `import numpy as np

# one die: six outcomes, each 1/6
die = np.arange(1, 7)
p = np.full(6, 1 / 6)              # adds up to 1

# two dice: all 36 pairs, counted by their sum
sums = die[:, None] + die[None, :]
counts = np.bincount(sums.ravel())[2:]

# mean and spread
s = sums.ravel()
s.mean(), s.std()                  # 7.0, 2.42

# many dice → a bell curve
rng = np.random.default_rng(0)
total = rng.integers(1, 7, size=(100_000, 4)).sum(axis=1)

# share of heads in many coin flips → 0.5
flips = rng.integers(0, 2, size=1000)
running = flips.cumsum() / np.arange(1, 1001)

# correlation: do two things rise together?
np.corrcoef(hours, score)[0, 1]    # 0.99

# Bayes, part 1: count first
spam, normal = 20, 80              # of 100 emails
spam * 0.75, normal * 0.10         # 15 and 8 say "free"

# Bayes, part 2: P(spam | "free")
p_free = 0.20 * 0.75 + 0.80 * 0.10
0.20 * 0.75 / p_free               # 0.652

# A/B test: is the gap bigger than luck?
gap = 145 / 1000 - 120 / 1000      # 0.025, interval -0.005 ... 0.055
p_value = 0.11                     # shuffle test: not significant

# a model's next word is a distribution
logits = np.array([3.1, 1.9, 1.4, 0.8, 0.0])
probs = np.exp(logits) / np.exp(logits).sum()

# cross-entropy: the loss is -log P(right answer)
-np.log(probs[0])                  # 0.488

# distributions
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
print('Bernoulli(0.3): P(1) %.1f, mean %.1f, var %.2f' % (stats.bernoulli(0.3).pmf(1), stats.bernoulli(0.3).mean(), stats.bernoulli(0.3).var()))
b = stats.binom(n=10, p=0.3)                       # successes in 10 tries, e.g. 10 emails, 30 percent opened
print('Binomial(10, 0.3): P(3) %.3f, P(at least 5) %.3f, mean %.1f' % (b.pmf(3), 1 - b.cdf(4), b.mean()))
po = stats.poisson(mu=4)                           # events per interval, e.g. 4 support tickets an hour
print('Poisson(4): P(0) %.3f, P(2) %.3f, P(more than 8) %.4f' % (po.pmf(0), po.pmf(2), 1 - po.cdf(8)))
print('Uniform(0, 10): mean %.1f, var %.2f' % (stats.uniform(0, 10).mean(), stats.uniform(0, 10).var()))
draws = rng.choice(['bug', 'billing', 'question'], size=10000, p=[0.5, 0.3, 0.2])   # categorical
print('Categorical counts', {k: int((draws == k).sum()) for k in ['bug', 'billing', 'question']})
n = stats.norm(loc=170, scale=10)                  # heights in cm
print('Normal: within 1, 2, 3 sd: %.3f %.3f %.3f' % tuple(n.cdf(170 + k * 10) - n.cdf(170 - k * 10) for k in (1, 2, 3)))
print('z-score of 195 cm: %.1f, taller than %.1f percent' % ((195 - 170) / 10, 100 * n.cdf(195)))

# entropy, KL, MLE and MAP, perplexity, bootstrap
import numpy as np
def H(p): p = np.asarray(p); return float(-(p[p > 0] * np.log2(p[p > 0])).sum()) + 0.0   # entropy in bits
print('entropy: fair coin %.2f, 90/10 coin %.2f, sure thing %.2f, fair die %.2f' % (H([.5, .5]), H([.9, .1]), H([1.0]), H([1 / 6] * 6)))
P = np.array([0.7, 0.2, 0.1]); Q = np.array([0.5, 0.3, 0.2])
KL = lambda p, q: float((p * np.log(p / q)).sum())                                   # in nats
CE = lambda p, q: float(-(p * np.log(q)).sum())
Hn = lambda p: float(-(p * np.log(p)).sum())
print('KL(P||Q) %.4f  KL(Q||P) %.4f  (not symmetric)' % (KL(P, Q), KL(Q, P)))
print('cross-entropy %.4f = entropy %.4f + KL %.4f' % (CE(P, Q), Hn(P), KL(P, Q)))
flips = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0])                                     # 7 heads in 10
grid = np.linspace(0.01, 0.99, 99)
loglik = flips.sum() * np.log(grid) + (len(flips) - flips.sum()) * np.log(1 - grid)
print('MLE of p: %.2f (= heads / flips = %.2f)' % (grid[loglik.argmax()], flips.mean()))
a, b = 2, 2                                                                          # a Beta(2, 2) prior: "probably near fair"
print('MAP with prior: %.3f, pulled toward 0.5' % ((flips.sum() + a - 1) / (len(flips) + a + b - 2)))
token_probs = np.array([0.5, 0.25, 0.8, 0.1])                                        # model's probability of each true next token
ce = -np.log(token_probs).mean()
print('cross-entropy %.3f nats, perplexity %.2f' % (ce, np.exp(ce)))
rng = np.random.default_rng(1)
acc = rng.random(200) < 0.82                                                         # 200 test answers, about 82 percent right
boots = [rng.choice(acc, size=len(acc), replace=True).mean() for _ in range(2000)]
print('accuracy %.3f, bootstrap 95 percent interval %.3f to %.3f' % (acc.mean(), *np.percentile(boots, [2.5, 97.5])))

# practice: solutions (each runs on its own)
${PY_PRACTICE}`;

// ---------------------------------------------------------------- snippets + real outputs
const PY_DIE = `die = np.arange(1, 7)
p = np.full(6, 1 / 6)
print(die)
print(p.round(3))
print(p.sum())`;
const OUT_DIE = `[1 2 3 4 5 6]
[0.167 0.167 0.167 0.167 0.167 0.167]
0.9999999999999999`;

const PY_TWO = `sums = die[:, None] + die[None, :]
counts = np.bincount(sums.ravel())[2:]
print(counts)          # sums 2 … 12
print(counts.sum())
print((counts / 36).round(2))`;
const OUT_TWO = `[1 2 3 4 5 6 5 4 3 2 1]
36
[0.03 0.06 0.08 0.11 0.14 0.17 0.14 0.11 0.08 0.06 0.03]`;

const PY_MEAN = `s = sums.ravel()          # all 36 sums
print(s.mean())
print(((s - 7) ** 2).mean().round(3))
print(s.std().round(2))
inside = (s >= 5) & (s <= 9)
print(inside.sum(), inside.mean().round(3))`;
const OUT_MEAN = `7.0
5.833
2.42
24 0.667`;

const PY_BELL = `rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=(100_000, 4))
total = rolls.sum(axis=1)
print(total[:8])
print(total.mean().round(2), total.std().round(2))
near = (total >= 11) & (total <= 17)
print(near.mean().round(3))`;
const OUT_BELL = `[16  5 17 19 18 13 14 18]
14.0 3.41
0.682`;

const PY_LLN = `rng = np.random.default_rng(1)
flips = rng.integers(0, 2, size=1000)
print(flips[:10])       # 1 = heads
running = flips.cumsum() / np.arange(1, 1001)
for n in [1, 10, 100, 1000]:
    print(n, running[n - 1].round(3))`;
const OUT_LLN = `[0 1 1 1 0 0 1 1 0 0]
1 0.0
10 0.5
100 0.5
1000 0.491`;

const PY_CORR = `hours = np.arange(1, 13)
score = np.array([42, 51, 50, 58, 66, 63,
                  72, 75, 80, 78, 88, 92])
lucky = np.array([61, 84, 47, 72, 90, 55,
                  68, 49, 81, 63, 76, 58])
print(np.corrcoef(hours, score)[0, 1].round(2))
print(np.corrcoef(hours, lucky)[0, 1].round(2))`;
const OUT_CORR = `0.99
-0.05`;

const PY_COUNT = `emails = 100
spam = 20
normal = emails - spam
print(spam / emails)      # P(spam)
print(spam * 0.75)        # spam with "free"
print(normal * 0.10)      # normal with "free"`;
const OUT_COUNT = `0.2
15.0
8.0`;

const PY_BAYES = `p_spam = 0.20
p_free_spam = 0.75   # P(free | spam)
p_free_ham = 0.10    # P(free | normal)
p_free = (p_spam * p_free_spam
          + (1 - p_spam) * p_free_ham)
print(round(p_free, 2))
print(round(p_spam * p_free_spam / p_free, 3))
print(15 / 23)`;
const OUT_BAYES = `0.23
0.652
0.6521739130434783`;

const PY_AB = `from scipy import stats
# prompt A: 120 good answers of 1,000; prompt B: 145 of 1,000
a, b, n = 120, 145, 1000
pa, pb = a / n, b / n
diff = pb - pa
se = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
print(pa, pb, round(diff, 3), round(se, 4))
print("95% interval", round(diff - 1.96 * se, 3), round(diff + 1.96 * se, 3))

# p-value: if A and B were really the same, how often would a gap this big appear?
rng = np.random.default_rng(0)
pool = np.r_[np.ones(a + b), np.zeros(2 * n - a - b)]
gaps = []
for _ in range(10_000):
    rng.shuffle(pool)
    gaps.append(pool[n:].mean() - pool[:n].mean())
print("p-value (shuffle test)", np.mean(np.abs(gaps) >= diff))
table = [[a, n - a], [b, n - b]]
print("p-value (chi-square)", round(stats.chi2_contingency(table, correction=False)[1], 3))

# same rates, 10x the users
a2, b2, n2 = 1200, 1450, 10_000
print("p-value with 10,000 each", stats.chi2_contingency([[a2, n2 - a2], [b2, n2 - b2]], correction=False)[1].round(8))`;
const OUT_AB = `0.12 0.145 0.025 0.0152
95% interval -0.005 0.055
p-value (shuffle test) 0.1117
p-value (chi-square) 0.099
p-value with 10,000 each 1.8e-07`;

const PY_SOFT = `words = ['mat', 'floor', 'sofa', 'roof', 'moon']
logits = np.array([3.1, 1.9, 1.4, 0.8, 0.0])
e = np.exp(logits)
print(e.round(2), e.sum().round(2))
probs = e / e.sum()
print(probs.round(3))
print(probs.sum(), words[probs.argmax()])`;
const OUT_SOFT = `[22.2   6.69  4.06  2.23  1.  ] 36.16
[0.614 0.185 0.112 0.062 0.028]
1.0 mat`;

const PY_CE = `for q in [0.9, 0.6, 0.3, 0.1, 0.01]:
    print(q, round(-np.log(q), 2))
print(round(-np.log(probs[0]), 3))   # 'mat'`;
const OUT_CE = `0.9 0.11
0.6 0.51
0.3 1.2
0.1 2.3
0.01 4.61
0.488`;

// ---------------------------------------------------------------- data
type XY = [number, number];
const m = (n: number | string) => String(n).replace('-', '−');
/** A bar from 0 up to h, centred on x. */
const barAt = (x: number, h: number, tone: Tone = '', w = 0.35) =>
  ({ pts: [[x - w, 0], [x + w, 0], [x + w, h], [x - w, h]] as XY[], tone });

const FACES = [1, 2, 3, 4, 5, 6];
const SUMS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const WAYS = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];

// 100,000 rolls of four dice (seed 0): how often each total 4 … 24 came up.
const BELL = [70, 333, 763, 1509, 2671, 4373, 6271, 7931, 9666, 10768, 11258, 10810,
  9643, 8142, 6042, 4379, 2679, 1540, 794, 279, 79];
const normal = (x: number) => (100 / (3.41 * Math.sqrt(2 * Math.PI))) * Math.exp(-((x - 14) ** 2) / (2 * 3.41 ** 2));

// Share of heads after n flips, n = 1 … 100 (seed 1).
const RUN = [0.0, 0.5, 0.667, 0.75, 0.6, 0.5, 0.571, 0.625, 0.556, 0.5, 0.545, 0.5, 0.462, 0.5, 0.467, 0.438, 0.471, 0.5, 0.474, 0.45,
  0.476, 0.5, 0.522, 0.542, 0.56, 0.538, 0.519, 0.536, 0.517, 0.5, 0.484, 0.469, 0.485, 0.471, 0.457, 0.444, 0.459, 0.447, 0.462, 0.45,
  0.439, 0.452, 0.442, 0.432, 0.422, 0.413, 0.404, 0.417, 0.429, 0.44, 0.431, 0.442, 0.434, 0.444, 0.455, 0.446, 0.456, 0.448, 0.441, 0.45,
  0.443, 0.452, 0.444, 0.438, 0.431, 0.439, 0.433, 0.441, 0.435, 0.443, 0.451, 0.458, 0.452, 0.446, 0.453, 0.461, 0.468, 0.462, 0.456, 0.45,
  0.444, 0.451, 0.458, 0.464, 0.459, 0.465, 0.471, 0.466, 0.461, 0.467, 0.473, 0.478, 0.484, 0.489, 0.495, 0.5, 0.495, 0.49, 0.495, 0.5];

const HOURS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const SCORE = [42, 51, 50, 58, 66, 63, 72, 75, 80, 78, 88, 92];
const LUCKY = [61, 84, 47, 72, 90, 55, 68, 49, 81, 63, 76, 58];
/** Least-squares line through the points, drawn from x = 0.5 to 12.5. */
function trend(ys: number[]): XY[] {
  const n = HOURS.length, mx = HOURS.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0;
  HOURS.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; });
  const k = sxy / sxx;
  return [[0.5, my + k * (0.5 - mx)], [12.5, my + k * (12.5 - mx)]];
}
const scatterPlane = (ys: number[], title: string, tone: Tone) => plane({
  x: [0, 12], y: [40, 100], unit: 17, unitY: 3, step: 2, stepY: 10, title,
  paths: [{ pts: trend(ys), tone, dash: true, thin: true }],
  points: HOURS.map((x, i) => ({ at: [x, ys[i]] as XY, tone })),
});

// 100 emails: the first 20 are spam. 15 spam and 8 normal ones say "free".
const SPAM_NO_FREE = new Set([3, 8, 12, 16, 19]);
const NORMAL_FREE = new Set([23, 31, 38, 47, 55, 64, 76, 89]);
const isSpam = (i: number) => i < 20;
const saysFree = (i: number) => (isSpam(i) ? !SPAM_NO_FREE.has(i) : NORMAL_FREE.has(i));

const WORDS = ['mat', 'floor', 'sofa', 'roof', 'moon'];
const LOGITS = [3.1, 1.9, 1.4, 0.8, 0.0];
const EXPS = [22.2, 6.69, 4.06, 2.23, 1.0];
const PROBS = [0.614, 0.185, 0.112, 0.062, 0.028];

const CE: { p: number; loss: number; tone: Tone }[] = [
  { p: 0.9, loss: 0.11, tone: 'keep' }, { p: 0.6, loss: 0.51, tone: 'keep' }, { p: 0.3, loss: 1.2, tone: 'a' },
  { p: 0.1, loss: 2.3, tone: 'a' }, { p: 0.01, loss: 4.61, tone: 'null' },
];

// ---------------------------------------------------------------- interview and practice
// added in December 2026 after a gap check (Python 3.13, NumPy 2.5.5, SciPy 1.18.1, SymPy)
const PY_DIST = `import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
print('Bernoulli(0.3): P(1) %.1f, mean %.1f, var %.2f' % (stats.bernoulli(0.3).pmf(1), stats.bernoulli(0.3).mean(), stats.bernoulli(0.3).var()))
b = stats.binom(n=10, p=0.3)                       # successes in 10 tries, e.g. 10 emails, 30 percent opened
print('Binomial(10, 0.3): P(3) %.3f, P(at least 5) %.3f, mean %.1f' % (b.pmf(3), 1 - b.cdf(4), b.mean()))
po = stats.poisson(mu=4)                           # events per interval, e.g. 4 support tickets an hour
print('Poisson(4): P(0) %.3f, P(2) %.3f, P(more than 8) %.4f' % (po.pmf(0), po.pmf(2), 1 - po.cdf(8)))
print('Uniform(0, 10): mean %.1f, var %.2f' % (stats.uniform(0, 10).mean(), stats.uniform(0, 10).var()))
draws = rng.choice(['bug', 'billing', 'question'], size=10000, p=[0.5, 0.3, 0.2])   # categorical
print('Categorical counts', {k: int((draws == k).sum()) for k in ['bug', 'billing', 'question']})
n = stats.norm(loc=170, scale=10)                  # heights in cm
print('Normal: within 1, 2, 3 sd: %.3f %.3f %.3f' % tuple(n.cdf(170 + k * 10) - n.cdf(170 - k * 10) for k in (1, 2, 3)))
print('z-score of 195 cm: %.1f, taller than %.1f percent' % ((195 - 170) / 10, 100 * n.cdf(195)))`;
const OUT_DIST = `Bernoulli(0.3): P(1) 0.3, mean 0.3, var 0.21
Binomial(10, 0.3): P(3) 0.267, P(at least 5) 0.150, mean 3.0
Poisson(4): P(0) 0.018, P(2) 0.147, P(more than 8) 0.0214
Uniform(0, 10): mean 5.0, var 8.33
Categorical counts {'bug': 4990, 'billing': 2989, 'question': 2021}
Normal: within 1, 2, 3 sd: 0.683 0.954 0.997
z-score of 195 cm: 2.5, taller than 99.4 percent`;
const PY_INFO = `import numpy as np
def H(p): p = np.asarray(p); return float(-(p[p > 0] * np.log2(p[p > 0])).sum()) + 0.0   # entropy in bits
print('entropy: fair coin %.2f, 90/10 coin %.2f, sure thing %.2f, fair die %.2f' % (H([.5, .5]), H([.9, .1]), H([1.0]), H([1 / 6] * 6)))
P = np.array([0.7, 0.2, 0.1]); Q = np.array([0.5, 0.3, 0.2])
KL = lambda p, q: float((p * np.log(p / q)).sum())                                   # in nats
CE = lambda p, q: float(-(p * np.log(q)).sum())
Hn = lambda p: float(-(p * np.log(p)).sum())
print('KL(P||Q) %.4f  KL(Q||P) %.4f  (not symmetric)' % (KL(P, Q), KL(Q, P)))
print('cross-entropy %.4f = entropy %.4f + KL %.4f' % (CE(P, Q), Hn(P), KL(P, Q)))
flips = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0])                                     # 7 heads in 10
grid = np.linspace(0.01, 0.99, 99)
loglik = flips.sum() * np.log(grid) + (len(flips) - flips.sum()) * np.log(1 - grid)
print('MLE of p: %.2f (= heads / flips = %.2f)' % (grid[loglik.argmax()], flips.mean()))
a, b = 2, 2                                                                          # a Beta(2, 2) prior: "probably near fair"
print('MAP with prior: %.3f, pulled toward 0.5' % ((flips.sum() + a - 1) / (len(flips) + a + b - 2)))
token_probs = np.array([0.5, 0.25, 0.8, 0.1])                                        # model's probability of each true next token
ce = -np.log(token_probs).mean()
print('cross-entropy %.3f nats, perplexity %.2f' % (ce, np.exp(ce)))
rng = np.random.default_rng(1)
acc = rng.random(200) < 0.82                                                         # 200 test answers, about 82 percent right
boots = [rng.choice(acc, size=len(acc), replace=True).mean() for _ in range(2000)]
print('accuracy %.3f, bootstrap 95 percent interval %.3f to %.3f' % (acc.mean(), *np.percentile(boots, [2.5, 97.5])))`;
const OUT_INFO = `entropy: fair coin 1.00, 90/10 coin 0.47, sure thing 0.00, fair die 2.58
KL(P||Q) 0.0851  KL(Q||P) 0.0920  (not symmetric)
cross-entropy 0.8869 = entropy 0.8018 + KL 0.0851
MLE of p: 0.70 (= heads / flips = 0.70)
MAP with prior: 0.667, pulled toward 0.5
cross-entropy 1.151 nats, perplexity 3.16
accuracy 0.825, bootstrap 95 percent interval 0.775 to 0.875`;

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const PS_QA = [
  card('1. What is a probability distribution?', 'Every possible outcome with its chance, adding up to 1. One die: six outcomes at 1/6 each (step 1). Two dice: sums 2 to 12, with 7 the most likely at 6/36 (step 2). An LLM’s next word is a distribution too (step 10).'),
  card('2. Mean, variance, standard deviation?', 'Mean: the centre, 7 for two dice. Variance: the average squared distance from the mean, 5.833. Standard deviation: its square root, 2.42, in the same units as the data (step 3). Outliers pull the mean and the variance hard; the median resists them.'),
  card('3. What is the normal distribution, and the central limit theorem?', 'The bell curve: about 68% within 1 std of the mean, 95% within 2. The central limit theorem: averages and sums of many independent values look normal even when the values do not, like 4 dice (step 4) or skewed waiting times (practice 4). The spread of an average shrinks like 1 / √n.'),
  card('4. What is the law of large numbers?', 'The share of an outcome settles on its true chance as trials grow: heads went from a swing of 0.40 after 47 flips to 0.491 after 1,000 (step 5). Small samples swing; never trust a score from a handful of examples.'),
  card('5. Correlation vs causation?', 'Correlation r, from −1 to 1, measures how two things rise together: hours vs score 0.99 (step 6). It does not show that one causes the other: ice cream and drownings both rise in summer. Only an experiment, such as an A/B test, shows cause.'),
  card('6. Explain Bayes’ rule with an example.', 'P(A | B) = P(B | A) · P(A) / P(B): update a prior belief with evidence. 20% of mail is spam; “free” appears in 75% of spam and 10% of normal mail, so P(spam | “free”) = 0.15 / 0.23 = 0.65 (steps 7–8). With a rare disease, even a good test gives mostly false alarms (practice 2).'),
  card('7. What do a p-value and a confidence interval tell you?', 'The p-value: if there were no real difference, how often you would see a gap this big; 0.11 for the two prompts, so not significant (step 9). The 95% interval gives a range for the true gap, −0.5 to 5.5 points; including 0 means “maybe no difference”.'),
  card('8. How would you run an A/B test for a new model or prompt?', 'Pick one main metric and the sample size first, split users or questions at random, run both at the same time, then test the gap and report its interval. Do not stop early when it looks good, and do not test 20 metrics and report the one that passed.'),
  card('9. What are cross-entropy and log loss?', 'The loss −log P(right answer): 0.11 when the model gives the right answer 0.9, 4.61 when it gives only 0.01 (step 11). It punishes confident mistakes hard. LLMs are trained to minimise the average cross-entropy of the next token.'),
  card('10. What is expected value, and where does it show up in AI?', 'The average outcome weighted by its chance: a die averages 3.5, so paying 4 to play loses 0.5 per game (practice 1). It shows up as pass@k, the chance of at least one right answer in k tries (0.6 per try → 0.936 in 3), and as the expected return in RL.'),
  card('11. Binomial or Poisson?', 'Binomial counts successes in a fixed number of yes/no trials (3 opens of 10 emails: 0.267); Poisson counts events in an interval at an average rate with no fixed number of trials (no tickets in an hour at 4 an hour: 0.018) (step 12).'),
  card('12. What is KL divergence, and how is it related to cross-entropy?', 'KL(P‖Q) is the extra surprise from using Q when the truth is P; it is never negative and not symmetric (0.0851 vs 0.0920). Cross-entropy = entropy of P + KL, and the entropy is fixed by the data, so minimising cross-entropy minimises KL (step 13).'),
  card('13. MLE versus MAP, and what is perplexity?', 'MLE picks the parameter that makes the data most likely (7 heads in 10 → 0.70); MAP also weighs a prior (Beta(2, 2) → 0.667), like L2 regularisation does. Perplexity is e to the average cross-entropy per token: 1.151 nats → 3.16 (step 13).'),
];

const PS_PRACTICE = [
  card('1. Expected value', 'You pay 4 to roll a die and win the number you roll. What do you win on average, and what is your profit per game?'),
  card('2. Bayes with a rare disease', '1% of people are sick. The test catches 99% of them, but also flags 5% of healthy people. You test positive: how likely are you to be sick?'),
  card('3. pass@k', 'An LLM solves a coding task 60% of the time, independently each try. What is the chance of at least one success in 1, 3 and 5 tries?'),
  card('4. The central limit theorem', 'Waiting times are skewed (exponential, std 2). Average 1, 25 and 100 of them many times: how does the spread of the average compare with 2 / √n?'),
  card('5. How sure is an eval score?', 'Your model gets 85 of 100 eval questions right. Give a 95% interval. How narrow does it get with 850 of 1,000?'),
  card('6. Two distributions', 'Chance of exactly 2 heads in 5 fair flips? Chance of no tickets in an hour when the average is 2 an hour?'),
  card('7. KL by hand', 'KL(P‖Q) in nats for P = [0.5, 0.5] and Q = [0.9, 0.1].'),
  card('8. Perplexity', 'A model’s average cross-entropy is 2.0 nats per token. What is its perplexity?'),
  card('9. Say it out loud', 'A manager says: “the new prompt scored 14.5% against 12%, ship it.” Explain, with no formulas, what you would check first and why.', 'keep'),
];

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '01-probability-statistics',
  code,
  factsTitle: 'The distribution',
  factsFoot: 'A distribution lists every outcome with its chance. The chances always add up to 1.',
  steps: [
  {
    label: 'Chance',
    title: 'Probability: how likely is each outcome',
    kind: 'Concept',
    body: [
      'Roll one fair die. There are six possible <strong>outcomes</strong>, 1 to 6, and each is equally likely. So each has probability <strong>1/6 ≈ 0.167</strong>.',
      'A probability is a number from 0 (never) to 1 (always). The list of all outcomes with their probabilities is a <strong>probability distribution</strong>. The bar chart draws it: one bar per face, each 1/6 tall.',
      'One rule never changes: the probabilities of all outcomes <strong>add up to 1</strong>, because one of them must happen. Python prints 0.9999999999999999 here, which is 1 with a tiny float rounding error.',
    ],
    example: { steps: [
      'P(roll a 3) = 1 outcome out of 6 = <strong>1/6</strong>.',
      'P(roll an even number) = 3 outcomes (2, 4, 6) out of 6 = <strong>3/6 = 0.5</strong>.',
      'All six: 6 × 1/6 = <strong>1</strong>.',
    ] },
    note: { title: 'In AI', text: 'A classifier that says “80% cat, 15% dog, 5% fox” is giving a distribution over three outcomes. It adds up to 1, just like the die.' },
    plain: [
      { term: 'outcome', means: 'One possible result of something random.', everyday: 'Rolling a die has 6 outcomes: 1, 2, 3, 4, 5 or 6.', ai: 'For a next-word model, each word in the vocabulary is one outcome.' },
      { term: 'probability P(…)', means: 'A number from 0 (never) to 1 (always) for how likely something is; P(roll a 3) reads “the chance of rolling a 3”.', everyday: 'A weather app’s 30% rain means P(rain) = 0.3.', ai: 'A model’s confidence in an answer is a probability.' },
      { term: 'probability distribution', means: 'The list of every outcome with its chance; the chances add up to 1.', everyday: 'A die: six faces, 1/6 each, 6 × 1/6 = 1.', ai: 'A classifier’s “80% cat, 15% dog, 5% fox” is a distribution.' },
      { term: 'float rounding error', means: 'Computers store most decimals slightly inaccurately, so sums can be off by a tiny amount.', everyday: '1/3 written as 0.333 loses a little; three of them make 0.999, not 1.', ai: 'Why code checks “close to 1” instead of “exactly 1”.' },
    ],
    lines: span(code, '# one die', 'p = np.full'),
    facts: [
      { label: 'Outcomes', value: '6', hot: true },
      { label: 'P(each)', value: '1/6', hint: '≈ 0.167' },
      { label: 'P(even)', value: '0.5', hint: '3 of 6' },
      { label: 'Total', value: '1', hint: 'always' },
    ],
    view: () => row(
      table({ title: 'one die', cols: ['face', 'P(face)'], wave: true,
        rows: [...FACES.map((f) => [f, '1/6 ≈ 0.167']), ['total', '1']],
        rowTone: (i) => (i === 6 ? 'keep' : ''), colTone: (j) => (j === 1 ? 'hot' : '') }),
      plane({ x: [0, 7], y: [0, 0.25], unit: 38, unitY: 640, stepY: 0.05, padL: 34, title: 'P(face)',
        polys: FACES.map((f) => barAt(f, 1 / 6)),
        caption: 'Six equal bars, 1/6 each.' }),
      col(
        codeBox(PY_DIE, 'python', 'die.py'),
        output(OUT_DIE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Two dice',
    title: 'Add two dice: not all sums are equal',
    kind: 'Step',
    body: [
      'Roll two dice and add them. The grid lists all <strong>36 pairs</strong>: the row is the first die, the column the second, and each cell is their sum. Every pair is equally likely, 1/36.',
      'Now count the cells for each sum. Only one pair makes 2 (1 + 1), but <strong>six</strong> make 7 (the blue diagonal). So <code>P(7) = 6/36 ≈ 0.17</code> while <code>P(2) = 1/36 ≈ 0.03</code>.',
      'The bar chart is that count. Adding random things makes the middle more likely than the edges, because there are more ways to land there.',
    ],
    example: { title: 'Count the ways', steps: [
      'Sum 2: only (1, 1) → <strong>1 way</strong>, 1/36 ≈ 0.03.',
      'Sum 4: (1, 3), (2, 2), (3, 1) → <strong>3 ways</strong>, 3/36 ≈ 0.08.',
      'Sum 7: (1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1) → <strong>6 ways</strong>, 6/36 ≈ 0.17.',
    ] },
    note: { title: 'NumPy trick', text: '<code>die[:, None] + die[None, :]</code> adds a column to a row, which builds the whole 6 × 6 grid at once (broadcasting).' },
    plain: [
      { term: 'equally likely', means: 'Every outcome has the same chance as every other.', everyday: 'Each of the 36 pairs of two dice has chance 1/36.', ai: 'A model that has learned nothing gives every word the same chance.' },
      { term: 'counting ways', means: 'Chance of a result = ways to get it ÷ all possible results, when all are equally likely.', everyday: 'Sum 7 comes from 6 of the 36 pairs: 6/36 ≈ 0.17.', ai: 'Many dataset statistics are just counts divided by a total.' },
      { term: 'broadcasting', means: 'NumPy stretches a column and a row to the same size so they can be added cell by cell.', everyday: 'A column 1–6 plus a row 1–6 fills a 6 × 6 table, like a times table.', ai: 'Used everywhere in model code to add a bias to every row at once.' },
    ],
    lines: span(code, '# two dice', 'counts = np.bincount'),
    facts: [
      { label: 'Pairs', value: '36' },
      { label: 'Sums', value: '2 … 12', hint: '11 outcomes' },
      { label: 'P(7)', value: '6/36', hint: '≈ 0.17', hot: true },
      { label: 'P(2)', value: '1/36', hint: '≈ 0.03' },
    ],
    view: () => row(
      table({ title: 'sum of two dice', sub: 'row = die 1, column = die 2', cols: FACES.map(String), lead: (i) => String(i + 1), wave: true,
        rows: FACES.map((a) => FACES.map((b) => a + b)),
        cellTone: (i, j) => (i + j + 2 === 7 ? 'hot' : i + j + 2 === 2 || i + j + 2 === 12 ? 'a' : '') }),
      col(
        plane({ x: [1, 13], y: [0, 6], unit: 22, unitY: 24, title: 'ways to get each sum',
          polys: SUMS.map((s, i) => barAt(s, WAYS[i], s === 7 ? 'hot' : s === 2 || s === 12 ? 'a' : 'b')) }),
        codeBox(PY_TWO, 'python', 'two_dice.py'),
        output(OUT_TWO, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Mean & spread',
    title: 'Mean and standard deviation',
    kind: 'Concept',
    body: [
      'Two numbers sum up a distribution. The <strong>mean</strong> (average) is its centre: add all 36 sums and divide by 36, and you get <strong>7</strong>.',
      'The <strong>standard deviation</strong> (std) says how far results usually land from the mean. Take each sum’s distance from 7, square it, average the squares (that is the <em>variance</em>, 5.833), then take the square root: <strong>2.42</strong>.',
      'The amber bars, 5 to 9, are within about one std of the mean. They hold 24 of the 36 pairs, <strong>67%</strong>.',
    ],
    example: { title: 'From distances to std', steps: [
      'Sum 2 is 5 away from 7; squared 25; it happens 1 way → 25.',
      'Sum 6 is 1 away; squared 1; 5 ways → 5. Sum 7 is 0 away → 0.',
      'Add all 36 squared distances: 210. Average: 210 / 36 = <strong>5.833</strong> (the variance).',
      '√5.833 = <strong>2.42</strong> (the standard deviation).',
    ] },
    note: { title: 'In AI', text: 'Inputs are often rescaled to mean 0 and std 1 before training (standardising), so a feature measured in thousands does not drown out one measured in tenths.' },
    plain: [
      { term: 'mean', means: 'The average: add all the values and divide by how many there are.', everyday: 'Scores 4, 6 and 8: (4 + 6 + 8) / 3 = 6.', ai: 'Training reports the mean loss over a batch of examples.' },
      { term: 'variance', means: 'The average of the squared distances from the mean.', everyday: 'Values 4 and 8, mean 6: distances 2 and 2, squared 4 and 4, average 4.', ai: 'Tracked to check that signals inside a network do not blow up or shrink.' },
      { term: 'standard deviation (std)', means: 'The square root of the variance: how far values usually land from the mean.', everyday: 'Variance 4 → std √4 = 2, so values sit about 2 from the mean.', ai: 'Starting weights of a network are drawn with a chosen std.' },
      { term: 'standardising', means: 'Subtract the mean, then divide by the std, so the data has mean 0 and std 1.', everyday: 'Height 180 cm when the mean is 170 and std is 10: (180 − 170) / 10 = 1.', ai: 'Done to inputs so big-unit features don’t drown out small-unit ones.' },
    ],
    lines: span(code, '# mean and spread', 's.mean()'),
    facts: [
      { label: 'Mean', value: '7', hint: 'the centre', hot: true },
      { label: 'Variance', value: '5.833', hint: 'avg squared distance' },
      { label: 'Std', value: '2.42', hint: '√variance', hot: true },
      { label: '5 … 9', value: '67%', hint: '24 of 36' },
    ],
    view: () => row(
      table({ title: 'distance from the mean', cols: ['sum', 'ways', 'sum − 7', '² × ways'], wave: true,
        rows: SUMS.map((s, i) => [s, WAYS[i], m(s - 7), (s - 7) ** 2 * WAYS[i]]),
        rowTone: (i) => (SUMS[i] === 7 ? 'keep' : SUMS[i] >= 5 && SUMS[i] <= 9 ? 'a' : ''),
        caption: 'Last column: (sum − 7)² × ways. Total 210; 210 / 36 = 5.833.' }),
      plane({ x: [1, 13], y: [0, 6], unit: 16, unitY: 30, step: 2, title: 'mean 7, std 2.42',
        polys: SUMS.map((s, i) => barAt(s, WAYS[i], s === 7 ? 'keep' : s >= 5 && s <= 9 ? 'a' : 'b')),
        paths: [{ pts: [[7, 0], [7, 6]], tone: 'keep', dash: true, thin: true }],
        points: [{ at: [7, 6], label: 'mean', side: 'right', tone: 'keep', ghost: true }] }),
      col(
        codeBox(PY_MEAN, 'python', 'mean_std.py'),
        output(OUT_MEAN, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'keep' : i === 3 ? 'a' : '') }),
      ),
    ),
  },
  {
    label: 'Bell curve',
    title: 'Add more dice: the bell curve',
    kind: 'Result',
    body: [
      'Now roll <strong>four</strong> dice 100,000 times and count each total from 4 to 24. The bars are those real counts, and they make a smooth hill: the <strong>bell curve</strong>, also called the <em>normal distribution</em>.',
      'The line on top is the ideal bell curve with the same mean (14) and std (3.41). The bars follow it closely. Like before, the totals within one std of the mean (11 to 17, green) hold about <strong>68%</strong> of the rolls.',
      'This happens whenever many small random effects add up, whatever each effect looks like on its own (one die is flat!). That fact is the <strong>central limit theorem</strong>.',
    ],
    example: { title: 'More dice, wider and smoother', steps: [
      '1 die: flat, mean 3.5, std 1.71.',
      '2 dice: a triangle, mean 7, std 2.42.',
      '4 dice: a bell, mean <strong>14</strong>, std <strong>3.41</strong>. The mean grows with the dice; the shape gets closer to the curve.',
    ] },
    note: { title: 'Where you see it', text: 'Measurement noise, people’s heights, the starting weights of a neural network and many prediction errors are close to a bell curve.' },
    plain: [
      { term: 'normal distribution (bell curve)', means: 'A smooth hill shape: most values near the mean, fewer and fewer further out.', everyday: 'Adult heights: most people are near average, very few are very tall or short.', ai: 'Neural network weights are often started as small bell-curve random numbers.' },
      { term: '68% within one std', means: 'In a bell curve, about 68% of values lie within one std of the mean.', everyday: 'Mean 14, std 3.41: about 68% of totals fall between 11 and 17.', ai: 'Used to judge if a reading is normal or unusual.' },
      { term: 'central limit theorem', means: 'Adding many small random effects gives a bell curve, whatever each effect looks like.', everyday: 'One die is flat, but the total of 4 dice is already bell-shaped.', ai: 'Why noise and errors in data are often bell-shaped.' },
      { term: 'random seed', means: 'A starting number that makes “random” numbers come out the same on every run.', everyday: 'Seed 0 always gives the same 100,000 rolls, so results can be checked.', ai: 'Fixed seeds make training runs repeatable.' },
    ],
    lines: span(code, '# many dice', 'total = rng'),
    facts: [
      { label: 'Dice', value: '4' },
      { label: 'Rolls', value: '100,000' },
      { label: 'Mean', value: '14.0', hot: true },
      { label: '11 … 17', value: '68%', hint: 'within 1 std' },
    ],
    view: () => row(
      col(
        plane({ x: [2, 26], y: [0, 12], unit: 13, unitY: 15, step: 4, stepY: 2, title: 'totals of 4 dice (thousands)',
          polys: BELL.map((c, i) => barAt(i + 4, c / 1000, i + 4 >= 11 && i + 4 <= 17 ? 'keep' : 'b', 0.4)),
          paths: [{ pts: fn(normal, 3, 25, 88), tone: 'a' }] }),
        table({ title: 'more dice', cols: ['dice', 'totals', 'mean', 'std'], wave: true,
          rows: [[1, '1 … 6', 3.5, 1.71], [2, '2 … 12', 7, 2.42], [4, '4 … 24', 14, 3.41]],
          rowTone: (i) => (i === 2 ? 'keep' : '') }),
      ),
      col(
        codeBox(PY_BELL, 'python', 'bell.py'),
        output(OUT_BELL, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Many trials',
    title: 'The law of large numbers',
    kind: 'Concept',
    body: [
      'Flip a fair coin 1,000 times (1 = heads) and after each flip work out the <strong>share of heads so far</strong>. The line shows the first 100 flips.',
      'At the start it swings wildly: 0 after 1 flip, 0.75 after 4, 0.40 after 47. As flips pile up the swings get smaller and the line settles near the true value, the dashed <strong>0.5</strong>. After 1,000 flips it is 0.491.',
      'That is the <strong>law of large numbers</strong>: the average of many trials gets close to the true probability. A few trials can be far off.',
    ],
    example: { steps: [
      'First 10 flips: 0 1 1 1 0 0 1 1 0 0 → 5 heads → <strong>0.5</strong>.',
      'After 47 flips: 19 heads → 19 / 47 ≈ <strong>0.40</strong>, well below 0.5.',
      'After 1,000 flips: 491 heads → <strong>0.491</strong>, within 0.01 of the truth.',
    ] },
    note: { title: 'In AI', text: 'This is why models need lots of data, and why an accuracy measured on 50 test examples should not be trusted much: it can easily be 10 points off.' },
    plain: [
      { term: 'trial', means: 'One run of a random experiment.', everyday: 'One coin flip is one trial; 1,000 flips are 1,000 trials.', ai: 'Each test example is one trial of the model.' },
      { term: 'running share', means: 'The share of successes so far, updated after every trial.', everyday: 'After 4 flips with 3 heads, the share is 3 / 4 = 0.75.', ai: 'Training curves show a running average of the loss.' },
      { term: 'law of large numbers', means: 'The average over many trials gets close to the true chance.', everyday: '10 flips can give 7 heads (0.7); 1,000 flips give close to 0.5.', ai: 'Why accuracy on 50 test examples is shaky and on 10,000 is reliable.' },
    ],
    lines: span(code, '# share of heads', 'running ='),
    facts: [
      { label: 'After 1', value: '0.0' },
      { label: 'After 47', value: '0.40', hint: 'a swing' },
      { label: 'After 1,000', value: '0.491', hot: true },
      { label: 'True value', value: '0.5' },
    ],
    view: () => row(
      col(
        plane({ x: [0, 100], y: [0, 1], unit: 4.2, unitY: 190, step: 10, stepY: 0.25, padL: 34, title: 'share of heads after n flips',
          paths: [
            { pts: [[0, 0.5], [100, 0.5]], tone: 'keep', dash: true, thin: true },
            { pts: RUN.map((v, i) => [i + 1, v] as XY) },
          ],
          points: [{ at: [90, 0.5], label: 'true 0.5', side: 'above', tone: 'keep', ghost: true }] }),
        table({ title: 'checkpoints', cols: ['flips', 'heads', 'share'], wave: true,
          rows: [[1, 0, '0.0'], [10, 5, 0.5], [100, 50, 0.5], [1000, 491, 0.491]],
          rowTone: (i) => (i === 3 ? 'keep' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
      ),
      col(
        codeBox(PY_LLN, 'python', 'flips.py'),
        output(OUT_LLN, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Correlation',
    title: 'Correlation: do two things move together?',
    kind: 'Concept',
    body: [
      'Twelve students. Left chart: hours studied (across) against exam score (up). The points climb together, almost on a line: the <strong>correlation</strong> is <code>r = 0.99</code>.',
      'Right chart: the same hours against each student’s lucky number. No pattern at all: <code>r = −0.05</code>, close to 0.',
      'r always runs from <strong>−1</strong> (one goes up exactly as the other goes down) through <strong>0</strong> (no straight-line link) to <strong>1</strong> (they rise together exactly). The dashed lines are the best straight line through each cloud.',
    ],
    example: { title: 'Read r', steps: [
      'r = 0.99: more hours, higher score, very reliably.',
      'r = −0.05: knowing the hours tells you nothing about the lucky number.',
      'r = −0.8 would mean: more of one, clearly less of the other.',
    ] },
    note: { title: 'Careful', text: 'Correlation is not causation. Ice-cream sales and sunburn rise together because of a third thing: sunny weather.' },
    plain: [
      { term: 'correlation (r)', means: 'A number from −1 to 1 for how well two things follow a straight-line link.', everyday: 'Hours studied and score: r = 0.99; hours and lucky number: r = −0.05.', ai: 'Used to spot input features that move with the thing to predict.' },
      { term: 'scatter plot', means: 'A chart with one dot per item, placed by two of its values.', everyday: '12 students, each a dot: hours across, score up.', ai: 'Used to look at data before choosing a model.' },
      { term: 'best straight line', means: 'The line that keeps the squared up-and-down misses to the points as small as possible.', everyday: 'A ruler laid through the dots so they sit evenly above and below it.', ai: 'This is linear regression, the simplest prediction model.' },
      { term: 'causation', means: 'One thing actually makes the other happen; correlation alone does not prove it.', everyday: 'Ice cream and sunburn rise together, but sunshine causes both.', ai: 'Models learn correlations, so they can pick up misleading shortcuts.' },
    ],
    lines: span(code, '# correlation', 'np.corrcoef'),
    facts: [
      { label: 'r (hours, score)', value: '0.99', hot: true },
      { label: 'r (hours, lucky)', value: '−0.05' },
      { label: 'Range', value: '−1 … 1' },
      { label: 'Students', value: '12' },
    ],
    view: () => row(
      scatterPlane(SCORE, 'hours → score: r = 0.99', 'keep'),
      scatterPlane(LUCKY, 'hours → lucky number: r = −0.05', 'a'),
      col(
        codeBox(PY_CORR, 'python', 'correlation.py'),
        output(OUT_CORR, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'a') }),
      ),
    ),
  },
  {
    label: 'Count',
    title: 'Bayes, part 1: count what you know',
    kind: 'Concept',
    body: [
      'An inbox of 100 emails: <strong>20 are spam</strong> (rose squares) and 80 are normal. So before reading anything, <code>P(spam) = 0.20</code>. That starting belief is called the <em>prior</em>.',
      'From past mail we also know how often the word “free” shows up: in <strong>75%</strong> of spam, but only in <strong>10%</strong> of normal mail. These are written <code>P(free | spam)</code> and <code>P(free | normal)</code>, where “|” reads “given”.',
      'Turn the percentages into counts: 75% of 20 spam is <strong>15</strong> emails, 10% of 80 normal is <strong>8</strong>. The squares marked <code>f</code> are those 23 emails.',
    ],
    example: { steps: [
      'P(spam) = 20 / 100 = <strong>0.20</strong>.',
      'Spam with “free”: 0.75 × 20 = <strong>15</strong>.',
      'Normal with “free”: 0.10 × 80 = <strong>8</strong>.',
    ] },
    note: { title: 'Tip', text: 'Bayes problems get much easier if you turn probabilities into counts of an imagined 100 (or 1,000) cases first.' },
    plain: [
      { term: 'prior', means: 'What you believe before seeing any new evidence.', everyday: '20 of 100 emails are spam, so before reading: P(spam) = 0.20.', ai: 'A spam filter starts from the share of spam it has seen before.' },
      { term: 'conditional probability P(A | B)', means: 'The chance of A when we already know B happened; “|” reads “given”.', everyday: 'P(umbrella | rain): on 9 of 10 rainy days you carry one → 0.9.', ai: 'P(free | spam) = 0.75: how often spam emails contain “free”.' },
      { term: 'from rates to counts', means: 'Turn chances into counts of an imagined 100 cases to make the sums easy.', everyday: '75% of 20 spam emails = 15 emails.', ai: 'A handy check on any probability a model or report gives.' },
    ],
    lines: span(code, '# Bayes, part 1', 'spam * 0.75'),
    facts: [
      { label: 'P(spam)', value: '0.20', hint: '20 of 100' },
      { label: 'P(free | spam)', value: '0.75', hint: '15 of 20' },
      { label: 'P(free | normal)', value: '0.10', hint: '8 of 80' },
      { label: 'P(spam | free)', value: '?', hint: 'next step', hot: true },
    ],
    view: () => row(
      dots({ title: '100 emails', sub: 'rose = spam, f = says “free”', n: 100, cols: 10,
        tone: (i) => (isSpam(i) ? 'null' : ''), mark: (i) => (saysFree(i) ? 'f' : '') }),
      col(
        table({ title: 'from rates to counts', cols: ['', 'emails', 'say “free”', 'count'], wave: true,
          rows: [['spam', 20, '75%', 15], ['normal', 80, '10%', 8], ['total', 100, '', 23]],
          rowTone: (i) => (i === 0 ? 'null' : i === 2 ? 'keep' : ''), colTone: (j) => (j === 3 ? 'hot' : '') }),
        codeBox(PY_COUNT, 'python', 'count.py'),
        output(OUT_COUNT, { title: 'Output' }),
      ),
    ),
  },
  {
    label: 'Bayes',
    title: 'Bayes, part 2: a new email says “free”',
    kind: 'Result',
    body: [
      'A new email arrives and it contains “free”. Is it spam? Keep only the emails that say “free” and fade the rest: <strong>15 spam</strong> and <strong>8 normal</strong> are left, 23 in all.',
      'So <code>P(spam | free) = 15 / 23 ≈ 0.65</code>. Seeing one word moved our belief from <strong>20%</strong> (the prior) to <strong>65%</strong> (the <em>posterior</em>). That update is <strong>Bayes’ rule</strong>.',
      'The formula does the same count with probabilities: <code>P(spam | free) = P(free | spam) · P(spam) / P(free)</code>, where P(free) = 0.20 · 0.75 + 0.80 · 0.10 = 0.23.',
    ],
    example: { title: 'Formula = counting', steps: [
      'Top: P(free | spam) · P(spam) = 0.75 · 0.20 = 0.15 (the 15 emails).',
      'Bottom: P(free) = 0.15 + 0.08 = 0.23 (all 23 “free” emails).',
      '0.15 / 0.23 = <strong>0.652</strong>, the same as 15 / 23.',
    ] },
    note: { title: 'In AI', text: 'Naive Bayes spam filters chain this update over every word in the email. The same rule explains why a positive result on a test for a rare disease is often a false alarm.' },
    plain: [
      { term: 'posterior', means: 'Your updated belief after seeing the evidence.', everyday: 'Spam chance goes from 20% to 65% once the email says “free”.', ai: 'A model’s output probability is a posterior given the input.' },
      { term: 'Bayes’ rule', means: 'P(A | B) = P(B | A) · P(A) / P(B): turns “B given A” into “A given B”.', everyday: '0.75 · 0.20 / 0.23 = 0.652, the same as 15 / 23.', ai: 'The basis of spam filters and of updating beliefs from data.' },
      { term: 'P(free) (chance of the evidence)', means: 'How often the evidence shows up at all, from every source added together.', everyday: '15 spam + 8 normal = 23 of 100 emails say “free”: 0.23.', ai: 'The bottom of Bayes’ rule, which makes the answers add up to 1.' },
      { term: 'Naive Bayes', means: 'A classifier that applies Bayes’ rule word by word, treating each word as separate.', everyday: '“free” raises the spam chance, “meeting” lowers it, one word at a time.', ai: 'One of the first spam filters; still a fast text-classifier baseline.' },
    ],
    lines: span(code, '# Bayes, part 2', '0.20 * 0.75 / p_free'),
    facts: [
      { label: 'Prior', value: '0.20', hint: 'before the word' },
      { label: 'P(free)', value: '0.23', hint: '23 of 100' },
      { label: 'P(spam | free)', value: '0.65', hint: '15 of 23', hot: true },
      { label: 'Change', value: '20% → 65%' },
    ],
    view: () => row(
      dots({ title: 'only emails with “free”', sub: '15 spam + 8 normal', n: 100, cols: 10,
        tone: (i) => (!saysFree(i) ? 'drop' : isSpam(i) ? 'null' : 'a'), mark: (i) => (saysFree(i) ? 'f' : '') }),
      col(
        table({ title: 'emails that say “free”', cols: ['', 'count', 'share'], wave: true,
          rows: [['spam', 15, '15 / 23 = 0.65'], ['normal', 8, '8 / 23 = 0.35'], ['total', 23, '1']],
          rowTone: (i) => (i === 0 ? 'null' : i === 1 ? 'a' : ''), colTone: (j) => (j === 2 ? 'hot' : '') }),
        codeBox(PY_BAYES, 'python', 'bayes.py'),
        output(OUT_BAYES, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'A/B test',
    title: 'Is the difference real? Intervals, p-values and A/B tests',
    kind: 'Concept',
    body: [
      'You test two prompts on 1,000 questions each. Prompt A gives a good answer <strong>120</strong> times (12%), prompt B <strong>145</strong> times (14.5%). B looks better by 2.5 points, but a fair coin also gives 47 heads one day and 53 the next (Many trials). Is the gap real, or luck?',
      'A <strong>95% confidence interval</strong> gives a range for the true gap: estimate ± 1.96 × its standard error. Here 0.025 ± 1.96 × 0.0152 = <strong>−0.005 … 0.055</strong>. The range includes 0, so “no real difference” is still possible.',
      'A <strong>p-value</strong> answers: <em>if</em> A and B were really the same, how often would a gap at least this big appear by luck? Shuffle all 2,000 results into two random groups 10,000 times: a gap of 2.5 points or more came up <strong>11%</strong> of the time (the chi-square test says 9.9%). The usual bar is 5%, so this is <strong>not significant</strong>. With the same rates on 10,000 questions each, p drops to 0.00000018: more data makes the same gap convincing.',
    ],
    example: { title: 'Read the result', steps: [
      'Hypothesis (the boring one, the “null”): A and B are equally good.',
      'Gap 0.025, interval −0.005 … 0.055 → includes 0.',
      'p = 0.11 > 0.05 → cannot rule out luck. Do not ship B on this alone.',
      'Same rates, 10× the data: p ≈ 2 × 10⁻⁷ → the gap is real.',
    ] },
    note: { title: 'Watch out', text: 'A p-value is not “the chance that B is better”. It is the chance of data this extreme if there were no difference. And a tiny p with a tiny gap can still not be worth shipping: look at the size of the gap and its interval, not only p.' },
    plain: [
      { term: 'confidence interval', means: 'A range that, built this way, holds the true value 95% of the time: estimate ± 1.96 standard errors.', everyday: '“Between 20 and 30 minutes away”, instead of a single guess.', ai: 'Report eval scores as 0.85 ± 0.07, not just 0.85.' },
      { term: 'standard error', means: 'The spread of an estimate from sample to sample; it shrinks like 1 / √n.', everyday: 'Asking 4× as many people halves the wobble in a poll.', ai: 'Why a 100-question eval cannot tell 84% from 86%.' },
      { term: 'p-value', means: 'If there were no real difference, the chance of a gap at least this big.', everyday: 'How often a fair coin gives 8 heads in 10: about 5% of the time.', ai: 'A/B tests on prompts, models and features use it to avoid chasing noise.' },
      { term: 'A/B test / significance', means: 'Show version A to one random group and B to another, then test whether the gap is bigger than luck (usually p < 0.05).', everyday: 'Two shop window designs on two random weeks.', ai: 'How teams decide whether a new model or prompt really helps users.' },
    ],
    lines: span(code, '# A/B test', 'p_value ='),
    facts: [
      { label: 'A, B', value: '12%, 14.5%' },
      { label: 'Gap, 95% interval', value: '−0.5 … 5.5 pts' },
      { label: 'p-value', value: '0.11', hint: '> 0.05', hot: true },
      { label: '10× the data', value: 'p ≈ 2e-7' },
    ],
    view: () => row(
      col(
        table({ title: 'two prompts, 1,000 questions each', cols: ['good', 'not good', 'rate'], lead: (i) => (i === 0 ? 'prompt A' : 'prompt B'),
          rows: [[120, 880, '12%'], [145, 855, '14.5%']], rowTone: (i) => (i === 1 ? 'keep' : '') }),
        table({ title: 'is the gap real?', cols: ['questions each', 'gap', '95% interval', 'p-value'], wave: true,
          rows: [['1,000', '2.5 pts', '−0.5 … 5.5', '0.11 (shuffle), 0.099'], ['10,000', '2.5 pts', 'narrower', '0.00000018']],
          rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
        callout('p &lt; 0.05 is the usual bar.<br>1,000 each: <strong>not significant</strong>. 10,000 each: <strong>significant</strong>.'),
      ),
      col(
        codeBox(PY_AB, 'python', 'ab_test.py'),
        output(OUT_AB, { title: 'Output', tone: (i) => (i === 1 ? 'a' : i === 2 || i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Next word',
    title: 'A language model outputs a distribution',
    kind: 'Concept',
    body: [
      'For “The cat sat on the …”, a language model gives every word in its vocabulary a raw score, called a <strong>logit</strong>. Here are five: mat 3.1, floor 1.9, sofa 1.4, roof 0.8, moon 0.0.',
      '<strong>Softmax</strong> turns scores into probabilities: raise <em>e</em> to each score (always positive), then divide by the total so they add up to 1. A higher score gets a much bigger share: “mat” gets <strong>0.614</strong>.',
      'The model then picks the next word from this distribution, often the most likely one. It is the same kind of distribution as the die, just with words as outcomes.',
    ],
    example: { title: 'Softmax by hand', steps: [
      'e³·¹ ≈ 22.2, e¹·⁹ ≈ 6.69, e¹·⁴ ≈ 4.06, e⁰·⁸ ≈ 2.23, e⁰ = 1.',
      'Total: 22.2 + 6.69 + 4.06 + 2.23 + 1 ≈ <strong>36.16</strong>.',
      'P(mat) = 22.2 / 36.16 ≈ <strong>0.614</strong>; P(moon) = 1 / 36.16 ≈ 0.028.',
    ] },
    note: { title: 'Temperature', text: 'Dividing the scores by a temperature above 1 before softmax flattens the bars (more surprising text); below 1 sharpens them.' },
    plain: [
      { term: 'vocabulary', means: 'All the words or word pieces (tokens) a model can output.', everyday: 'A menu: the model can only order what is on it.', ai: 'Large language models have vocabularies of tens of thousands of tokens.' },
      { term: 'logit', means: 'A raw score a model gives each option before turning scores into chances; any number, even negative.', everyday: 'Judges’ raw points before they are turned into percentages.', ai: 'The last layer of a language model outputs one logit per vocabulary word.' },
      { term: 'e and e^x', means: 'e ≈ 2.718 is a fixed number; e^x means e raised to the power x, which is always positive.', everyday: 'e⁰ = 1, e¹ ≈ 2.72, e² ≈ 7.39.', ai: 'Softmax uses e^x so every score becomes a positive amount.' },
      { term: 'softmax / temperature', means: 'Softmax: e^score ÷ total, so scores become chances adding to 1. Temperature divides scores first.', everyday: 'Scores 2 and 1: e² = 7.39, e¹ = 2.72 → 0.73 and 0.27.', ai: 'Every chatbot picks its next word from a softmax; the temperature setting tunes it.' },
    ],
    lines: span(code, '# a model', 'probs = np.exp'),
    facts: [
      { label: 'P(mat)', value: '0.614', hot: true },
      { label: 'P(floor)', value: '0.185' },
      { label: 'P(sofa)', value: '0.112' },
      { label: 'Total', value: '1' },
    ],
    view: () => row(
      table({ title: '“The cat sat on the …”', cols: ['word', 'logit', 'e^logit', 'P = e / 36.16'], wave: true,
        rows: WORDS.map((w, i) => [w, LOGITS[i], EXPS[i], PROBS[i]]),
        check: { head: '', cell: (i) => bar(PROBS[i], '', i === 0 ? 'keep' : '') },
        rowTone: (i) => (i === 0 ? 'keep' : ''), colTone: (j) => (j === 3 ? 'hot' : '') }),
      col(
        codeBox(PY_SOFT, 'python', 'softmax.py'),
        output(OUT_SOFT, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Cross-entropy',
    title: 'Cross-entropy: the loss of a guess',
    kind: 'Why it matters',
    body: [
      'How do we score a model that outputs probabilities? Look only at the probability it gave the <strong>right answer</strong>, and take <code>−log</code> of it. This is the <strong>cross-entropy loss</strong>.',
      'The curve shows −log p. Right and sure (p = 0.9) costs only <strong>0.11</strong>. Unsure (p = 0.3) costs 1.2. Confident and wrong, only 0.01 on the right answer, costs <strong>4.61</strong>: the curve shoots up near 0.',
      'If the right word above was “mat”, the model gave it 0.614, so its loss is −log 0.614 = <strong>0.488</strong>. Training nudges the weights to lower the average of this loss over millions of examples.',
    ],
    example: { steps: [
      '−log 0.9 = <strong>0.11</strong>: small loss, good guess.',
      '−log 0.1 = <strong>2.30</strong>: the right answer looked unlikely.',
      '−log 1 = 0: a perfect, certain answer costs nothing. −log 0 would be infinite.',
    ] },
    note: { title: 'Maximum likelihood', text: 'Minimising cross-entropy is the same as making the training data as likely as possible under the model. Almost every classifier and language model is trained this way.' },
    plain: [
      { term: 'loss', means: 'One number for how wrong a model was; lower is better.', everyday: 'Points taken off a test answer.', ai: 'Training changes the weights to make the average loss smaller.' },
      { term: 'log / −log p', means: 'log p (natural log) is the power you raise e to, to get p; −log p flips it to a positive cost.', everyday: '−log 0.5 ≈ 0.69, −log 0.9 ≈ 0.11, −log 1 = 0.', ai: 'Turns a small chance on the right answer into a big penalty.' },
      { term: 'cross-entropy loss', means: '−log of the chance the model gave the right answer.', everyday: 'The model gave “mat” 0.614 and it was right: −log 0.614 = 0.488.', ai: 'The standard loss for classifiers and for training language models.' },
      { term: 'maximum likelihood', means: 'Pick the settings that make the data you saw as likely as possible.', everyday: '7 heads in 10 flips → the best guess for the coin’s heads chance is 0.7.', ai: 'Minimising cross-entropy is exactly this, for almost every AI model.' },
    ],
    lines: span(code, '# cross-entropy', '-np.log'),
    facts: [
      { label: 'p = 0.9', value: '0.11', hint: 'right and sure', hot: true },
      { label: 'p = 0.3', value: '1.20' },
      { label: 'p = 0.01', value: '4.61', hint: 'confident, wrong' },
      { label: '“mat”', value: '0.488', hint: '−log 0.614' },
    ],
    view: () => row(
      plane({ x: [0, 1], y: [0, 5], unit: 300, unitY: 40, step: 0.25, stepY: 1, title: 'loss = −log p(right answer)',
        paths: [{ pts: fn((p) => -Math.log(p), 0.0067, 1, 120) }],
        points: CE.map((c) => ({ at: [c.p, c.loss] as XY, tone: c.tone, label: `${c.loss}`, side: c.p >= 0.6 ? 'above' as const : 'right' as const })) }),
      col(
        codeBox(PY_CE, 'python', 'cross_entropy.py'),
        output(OUT_CE, { title: 'Output', tone: (i) => (i < 2 || i === 5 ? 'keep' : i === 4 ? 'null' : 'a') }),
        callout('The right word “mat” got 0.614 → loss <strong>0.488</strong>.', 'keep'),
      ),
    ),
  },
  {
    label: 'Distributions',
    title: 'The distributions you meet: Bernoulli, binomial, Poisson, uniform, categorical, normal',
    kind: 'Concept',
    body: [
      'A <strong>distribution</strong> says how likely each outcome is. <strong>Bernoulli</strong> is one yes/no trial (an email opened with p = 0.3: mean 0.3, variance 0.21). <strong>Binomial</strong> counts successes in n trials: 3 opens out of 10 has probability 0.267, and 5 or more 0.150. <strong>Poisson</strong> counts events in an interval at a known rate: with 4 tickets an hour on average, a quiet hour has probability 0.018 and more than 8 tickets 0.0214.',
      '<strong>Uniform</strong> makes every value in a range equally likely (0 to 10: mean 5, variance 8.33). <strong>Categorical</strong> picks one of several labels: 10,000 draws with probabilities 0.5, 0.3, 0.2 gave 4,990, 2,989 and 2,021. A language model’s next-token choice is one categorical draw.',
      'The <strong>normal</strong> (Gaussian) puts 68.3, 95.4 and 99.7 percent within 1, 2 and 3 standard deviations. A <strong>z-score</strong> says how many standard deviations a value is from the mean: 195 cm with mean 170 and sd 10 is z = 2.5, taller than 99.4 percent.',
    ],
    example: { title: 'Pick the distribution', steps: [
      'One yes/no: Bernoulli. Yes count over n tries: binomial.',
      'Count of events per hour or page: Poisson.',
      'One label out of several: categorical.',
      'Sums of many small effects, measurement noise: normal.',
    ] },
    note: { title: 'In AI', text: 'Classification losses assume Bernoulli (binary) or categorical (multi-class) outputs, regression with squared error assumes normal noise, weights are initialised from normal or uniform distributions, and Poisson models request counts for capacity planning.' },
    plain: [
      { term: 'binomial', means: 'Number of successes in n independent yes/no tries.', everyday: 'How many of 10 calls get answered.', ai: 'Accuracy on n test items.' },
      { term: 'Poisson', means: 'Count of events in a fixed interval at an average rate.', everyday: 'Customers walking in per hour.', ai: 'Requests per second.' },
      { term: 'z-score', means: 'Distance from the mean in standard deviations.', everyday: '“Two and a half sizes above average.”', ai: 'Scaling, anomaly checks.' },
    ],
    lines: span(code, '# distributions', 'z-score of 195'),
    facts: [
      { label: 'Binomial P(3 of 10)', value: '0.267' },
      { label: 'Poisson P(0) at 4/hour', value: '0.018' },
      { label: 'Normal within 2 sd', value: '95.4 percent', hot: true },
      { label: 'z of 195 cm', value: '2.5' },
    ],
    view: () => row(
      table({ title: 'which and when', cols: ['example', 'mean'], lead: (i) => ['Bernoulli(0.3)', 'Binomial(10, 0.3)', 'Poisson(4)', 'Uniform(0, 10)', 'Normal(170, 10)'][i],
        rows: [['one email opened?', '0.3'], ['opens out of 10', '3'], ['tickets per hour', '4'], ['a random number', '5'], ['heights', '170']], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_DIST, 'python', 'distributions.py'), output(OUT_DIST, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Entropy, KL, MLE',
    title: 'Entropy, KL divergence, MLE and MAP, perplexity and the bootstrap',
    kind: 'Why it matters',
    body: [
      '<strong>Entropy</strong> measures uncertainty: a fair coin has 1 bit, a 90/10 coin 0.47, a sure thing 0, a fair die 2.58. <strong>KL divergence</strong> measures how far a model Q is from the truth P; it is not symmetric (0.0851 one way, 0.0920 the other). Cross-entropy, the training loss, is exactly entropy + KL (0.8869 = 0.8018 + 0.0851), so minimising cross-entropy minimises KL.',
      '<strong>Maximum likelihood</strong> (MLE) picks the parameter that makes the data most likely: 7 heads in 10 flips gives p = 0.70, the share of heads. <strong>MAP</strong> adds a prior belief: a Beta(2, 2) prior that coins are near fair pulls it to 0.667. Minimising cross-entropy is MLE; weight decay is MAP with a normal prior.',
      '<strong>Perplexity</strong> = e^(average cross-entropy): 1.151 nats gives 3.16, as if the model were choosing among about 3 equally likely tokens. The <strong>bootstrap</strong> resamples the test set with replacement to get an interval for any metric: accuracy 0.825, with a 95 percent interval of 0.775 to 0.875 on 200 answers.',
    ],
    example: { title: 'MLE for a coin', steps: [
      'Data: 7 heads, 3 tails.',
      'Likelihood L(p) = p⁷ (1 − p)³; take the log.',
      'Slope 7/p − 3/(1 − p) = 0 → p = 0.7.',
      'With a prior, MAP = (7 + 1) / (10 + 2) = 0.667.',
    ] },
    note: { title: 'In AI', text: 'KL appears in distillation, RLHF (a KL penalty keeps the tuned model near the base) and VAEs; perplexity is the standard language-model score; and a bootstrap interval stops you from shipping a model that is only ahead by noise (step 9).' },
    plain: [
      { term: 'entropy', means: 'Average surprise of a distribution, in bits or nats.', everyday: 'How hard tomorrow’s weather is to guess.', ai: 'Uncertainty of predictions.' },
      { term: 'KL divergence', means: 'Extra surprise from using Q when the truth is P.', everyday: 'The cost of using last year’s map.', ai: 'Distillation, RLHF penalty.' },
      { term: 'MLE vs MAP', means: 'Best fit to the data alone vs data plus a prior belief.', everyday: 'Judging a new player on 10 games vs on 10 games and the league average.', ai: 'Cross-entropy vs weight decay.' },
      { term: 'perplexity', means: 'e to the average cross-entropy: an effective number of choices.', everyday: 'How many doors the model is guessing between.', ai: 'Language-model score.' },
    ],
    lines: span(code, '# entropy, KL, MLE', 'bootstrap 95 percent'),
    facts: [
      { label: 'Entropy, fair coin', value: '1 bit' },
      { label: 'CE = H + KL', value: '0.8869 = 0.8018 + 0.0851', hot: true },
      { label: 'MLE / MAP', value: '0.70 / 0.667' },
      { label: 'Perplexity', value: '3.16' },
    ],
    view: () => row(
      table({ title: 'P = [0.7, 0.2, 0.1], Q = [0.5, 0.3, 0.2]', cols: ['nats'], lead: (i) => ['entropy H(P)', 'KL(P‖Q)', 'KL(Q‖P)', 'cross-entropy H(P, Q)'][i],
        rows: [['0.8018'], ['0.0851'], ['0.0920'], ['0.8869']], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_INFO, 'python', 'entropy_kl_mle.py'), output(OUT_INFO, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 || i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Thirteen questions interviewers ask about probability and statistics',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step whose numbers prove it.',
      'The most asked are 6 (Bayes, often as the rare-disease puzzle), 7 (p-values) and 8 (how you would run an A/B test). For AI engineering roles, 9 (cross-entropy) and 10 (pass@k) come up too.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example with a number from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Two classic slips: saying a p-value is “the chance the result is true”, and forgetting the base rate in Bayes. Practise the rare-disease puzzle until 0.167 feels obvious.' },
    view: () => row(col(...PS_QA.slice(0, 7)), col(...PS_QA.slice(7))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (the last part of the code panel); they run on their own.',
      'Exercise 2 surprises almost everyone: with a positive result from a 99% test you are only 16.7% likely to be sick, because healthy people are so many more that their 5% false alarms outnumber the real cases.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Write down what you expect before you run anything.',
      'Work it out by hand, counting people where you can (out of 10,000, how many?).',
      'Compare with the output lines for that exercise (they start P1 … P8).',
      'Change one number and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'How many questions per prompt would you need for the 2.5-point gap of step 9 to reach p < 0.05? Try 2,000, 3,000 and 5,000 each with the chi-square test and find roughly where it crosses.' },
    lines: span(code, '# practice', 'print("P8"'),
    view: () => row(
      col(...PS_PRACTICE),
      col(codeBox(PY_PRACTICE, 'python', 'practice.py'), output(OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : i === 8 ? 'drop' : i === 9 ? 'keep' : '') })),
    ),
  },
  ],
};
