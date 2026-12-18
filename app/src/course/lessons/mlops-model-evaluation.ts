// 15 · Model Evaluation in production: choosing what to ship and proving it
// works. Metrics and cut-offs chosen for the decision and its costs, time-based
// splits, paired bootstrap and McNemar to tell a real win from noise, slices
// and fairness, calibration, reproducible evaluation reports, A/B tests and the
// peeking trap, off-policy evaluation with inverse propensity scoring, checking
// an LLM judge, and contamination checks with eval set refreshes. It builds on
// 05 Model Evaluation (metrics) and 10 RAG Evaluation (answers and retrieval).
//
// The code runs scikit-learn 1.10.0, SciPy 1.18.1, NumPy and pandas (Python
// 3.13). All data is simulated: fraud from make_classification, a drifting
// 24-month history, A/B and offer logs from a simulator, and a stand-in LLM
// judge that is a made-up function with built-in length and position bias.
// The rupee costs are illustrative. Every output below was printed by running
// the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_DECIDE = String.raw`# 1. Evaluate for the decision: the most accurate fraud model is not the one that loses the least money
import numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score

X, y = make_classification(n_samples=60000, n_features=20, n_informative=8, weights=[0.97], flip_y=0.01, class_sep=0.8, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.25, random_state=0, stratify=ytr)   # cut-off is chosen on validation
MISS, REVIEW = 5000, 200                                              # rupees lost per missed fraud, cost of one manual review
models = {'logistic': LogisticRegression(max_iter=2000), 'forest': RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=-1),
          'boosting': HistGradientBoostingClassifier(random_state=0)}
for m in models.values(): m.fit(Xfit, yfit)
P = {name: m.predict_proba(Xte)[:, 1] for name, m in models.items()}
PV = {name: m.predict_proba(Xval)[:, 1] for name, m in models.items()}
def cost(p, t, yy=None):
    yy = yte if yy is None else yy
    return MISS * ((p < t) & (yy == 1)).sum() + REVIEW * ((p >= t) & (yy == 0)).sum()
print('always "not fraud": accuracy %.4f, cost %s rupees' % (1 - yte.mean(), format(MISS * yte.sum(), ',')))
CUT = {}
for name, p in P.items():
    best_t = min(np.linspace(0.01, 0.9, 90), key=lambda t: cost(PV[name], t, yval)); CUT[name] = best_t
    print('%-8s | accuracy at 0.5 %.4f | AUC %.4f | cost at 0.5 %10s | cut-off from validation %.2f -> cost %10s'
          % (name, ((p >= 0.5) == yte).mean(), roc_auc_score(yte, p), format(cost(p, 0.5), ','), best_t, format(cost(p, best_t), ',')))`;
const OUT_DECIDE = String.raw`always "not fraud": accuracy 0.9648, cost 4,220,000 rupees
logistic | accuracy at 0.5 0.9765 | AUC 0.8430 | cost at 0.5  2,724,000 | cut-off from validation 0.05 -> cost  1,819,600
forest   | accuracy at 0.5 0.9819 | AUC 0.9131 | cost at 0.5  2,103,000 | cut-off from validation 0.09 -> cost  1,040,400
boosting | accuracy at 0.5 0.9856 | AUC 0.9183 | cost at 0.5  1,542,600 | cut-off from validation 0.04 -> cost  1,056,400`;
const PY_SPLIT = String.raw`# 2. Split like production: a random split scores the past; a time split scores the future you will face
g = np.random.default_rng(1)
rows = []
for month in range(1, 25):
    n = 2000; Z = g.normal(size=(n, 6))
    w = np.array([1.2, -0.8, 0.6, 0.0, 0.5, 0.0]) + (month / 24) * np.array([-0.9, 0.6, 0.0, 0.9, 0.0, 0.0])   # habits shift slowly
    yy = (g.random(n) < 1 / (1 + np.exp(-(Z @ w - 1.5)))).astype(int)
    rows.append(pd.DataFrame(Z, columns=['f%d' % i for i in range(6)]).assign(month=month, label=yy))
hist = pd.concat(rows, ignore_index=True); F = ['f%d' % i for i in range(6)]
def fit_auc(train, test):
    m = HistGradientBoostingClassifier(random_state=0).fit(train[F], train['label'])
    return roc_auc_score(test['label'], m.predict_proba(test[F])[:, 1])
a, b = train_test_split(hist, test_size=0.25, random_state=0)
print('random split over all 24 months:        AUC %.3f' % fit_auc(a, b))
print('train months 1-18, test months 19-24:   AUC %.3f' % fit_auc(hist[hist.month <= 18], hist[hist.month > 18]))
print('train months 13-18 only, test 19-24:    AUC %.3f' % fit_auc(hist[(hist.month >= 13) & (hist.month <= 18)], hist[hist.month > 18]))
for start in [7, 10, 13, 16]:                                          # walk-forward: train on 6 months, test on the next 3
    tr = hist[(hist.month >= start - 6) & (hist.month < start)]; te = hist[(hist.month >= start) & (hist.month < start + 3)]
    print('walk-forward: train months %2d-%2d, test %2d-%2d: AUC %.3f' % (start - 6, start - 1, start, start + 2, fit_auc(tr, te)))`;
const OUT_SPLIT = String.raw`random split over all 24 months:        AUC 0.770
train months 1-18, test months 19-24:   AUC 0.727
train months 13-18 only, test 19-24:    AUC 0.754
walk-forward: train months  1- 6, test  7- 9: AUC 0.796
walk-forward: train months  4- 9, test 10-12: AUC 0.768
walk-forward: train months  7-12, test 13-15: AUC 0.763
walk-forward: train months 10-15, test 16-18: AUC 0.767`;
const PY_SIGNIF = String.raw`# 3. Is the winner really better? Paired bootstrap and McNemar on the same test set
from scipy.stats import binomtest
bs = np.random.default_rng(2)
pf, pb = P['forest'], P['boosting']
n = len(yte); diffs = []
for _ in range(1000):
    idx = bs.integers(0, n, n)                                          # same resampled rows for both models: a paired comparison
    diffs.append((cost(pb[idx], CUT['boosting'], yte[idx]) - cost(pf[idx], CUT['forest'], yte[idx])) / len(idx) * 1000)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print('boosting minus forest, rupees per 1,000 transactions: %.0f (95%% range %.0f to %.0f)' % (np.mean(diffs), lo, hi))
print('forest wins in %.0f%% of resamples' % (100 * np.mean(np.array(diffs) > 0)))
right_f, right_b = (pf >= 0.5) == yte, (pb >= 0.5) == yte
only_b, only_f = int((right_b & ~right_f).sum()), int((right_f & ~right_b).sum())
print('accuracy at 0.5: boosting right where forest wrong %d times, the reverse %d times' % (only_b, only_f))
print('McNemar exact p-value %.2g -> the accuracy gap is %s' % (binomtest(only_b, only_b + only_f).pvalue,
      'real' if binomtest(only_b, only_b + only_f).pvalue < 0.05 else 'not proven'))`;
const OUT_SIGNIF = String.raw`boosting minus forest, rupees per 1,000 transactions: 691 (95% range -1800 to 3142)
forest wins in 70% of resamples
accuracy at 0.5: boosting right where forest wrong 121 times, the reverse 31 times
McNemar exact p-value 9.2e-14 -> the accuracy gap is real`;
const PY_SLICES = String.raw`# 4. Slices: one overall number hides groups where the model catches less fraud or bothers more honest people
flag = P['boosting'] >= CUT['boosting']
def slice_stats(mask):
    pos, neg = mask & (yte == 1), mask & (yte == 0)
    return int(mask.sum()), int(pos.sum()), flag[pos].mean(), flag[neg].mean()
slices = {'all transactions': np.ones(len(yte), bool),
          'slice A: top 15% of f4': Xte[:, 4] > np.quantile(Xte[:, 4], 0.85),
          'slice B: top 15% of f17': Xte[:, 17] > np.quantile(Xte[:, 17], 0.85)}
for name, m in slices.items():
    n_, pos, rec, fpr = slice_stats(m)
    print('%-24s %5d rows, %3d frauds | fraud caught %.0f%% | honest customers sent to review %.1f%%' % (name, n_, pos, 100 * rec, 100 * fpr))
mB = slices['slice B: top 15% of f17'] & (yte == 1)
boot = [flag[np.random.default_rng(i).choice(np.where(mB)[0], mB.sum())].mean() for i in range(1000)]
print('slice B has only %d frauds: fraud caught %.0f%%, 95%% range %.0f%% to %.0f%%' % (mB.sum(), 100 * flag[mB].mean(), *np.percentile(100 * np.array(boot), [2.5, 97.5])))
A = slices['slice A: top 15% of f4']
print('an honest customer in slice A is %.1fx as likely to be reviewed as one outside it' % (flag[A & (yte == 0)].mean() / flag[~A & (yte == 0)].mean()))`;
const OUT_SLICES = String.raw`all transactions         24000 rows, 844 frauds | fraud caught 79% | honest customers sent to review 3.5%
slice A: top 15% of f4    3600 rows, 200 frauds | fraud caught 82% | honest customers sent to review 8.6%
slice B: top 15% of f17   3600 rows,  25 frauds | fraud caught 40% | honest customers sent to review 0.7%
slice B has only 25 frauds: fraud caught 40%, 95% range 20% to 60%
an honest customer in slice A is 3.3x as likely to be reviewed as one outside it`;
const PY_CALIB = String.raw`# 5. Calibration: when the model says 30%, does it happen 30% of the time? Measure it, then fix it
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
def reliability(p, yy, bins=(0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0)):
    idx = np.digitize(p, bins[1:-1]); out, ece = [], 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any(): out.append((bins[b], bins[b + 1], int(m.sum()), p[m].mean(), yy[m].mean())); ece += m.mean() * abs(p[m].mean() - yy[m].mean())
    return out, ece
for name in ['forest', 'boosting']:
    table_, ece = reliability(P[name], yte)
    print('%-8s ECE %.4f, Brier %.4f | ' % (name, ece, brier_score_loss(yte, P[name])) +
          ' '.join('[%.2f-%.2f] %.3f vs %.3f' % (a, b, pm, ym) for a, b, c, pm, ym in table_[-3:]))
cal = CalibratedClassifierCV(FrozenEstimator(models['forest']), method='isotonic').fit(Xval, yval)   # fit on validation, never test
pc = cal.predict_proba(Xte)[:, 1]; table_, ece = reliability(pc, yte)
print('forest + isotonic ECE %.4f, Brier %.4f | ' % (ece, brier_score_loss(yte, pc)) +
      ' '.join('[%.2f-%.2f] %.3f vs %.3f' % (a, b, pm, ym) for a, b, c, pm, ym in table_[-3:]))
print('AUC before %.4f, after %.4f: isotonic adds a few ties, so the ranking barely moves' % (roc_auc_score(yte, P['forest']), roc_auc_score(yte, pc)))`;
const OUT_CALIB = String.raw`forest   ECE 0.0155, Brier 0.0152 | [0.10-0.20] 0.137 vs 0.101 [0.20-0.40] 0.281 vs 0.492 [0.40-1.00] 0.709 vs 0.947
boosting ECE 0.0031, Brier 0.0126 | [0.10-0.20] 0.133 vs 0.154 [0.20-0.40] 0.281 vs 0.387 [0.40-1.00] 0.864 vs 0.918
forest + isotonic ECE 0.0028, Brier 0.0131 | [0.10-0.20] 0.119 vs 0.135 [0.20-0.40] 0.235 vs 0.324 [0.40-1.00] 0.887 vs 0.866
AUC before 0.9131, after 0.9122: isotonic adds a few ties, so the ranking barely moves`;
const PY_REPORT = String.raw`# 6. A reproducible evaluation report: pinned data, code and seed, metrics with ranges, and a written decision
import hashlib, json
def h(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
def bootstrap_cost(p, t, seed=0, reps=500):
    r = np.random.default_rng(seed); n = len(yte)
    vals = [cost(p[i], t, yte[i]) / n * 1000 for i in (r.integers(0, n, n) for _ in range(reps))]
    return round(float(np.mean(vals))), [round(float(v)) for v in np.percentile(vals, [2.5, 97.5])]
report = {'eval_set': {'rows': int(len(yte)), 'frauds': int(yte.sum()), 'hash': h(Xte)},
          'seed': 0, 'cost_model': {'missed_fraud': MISS, 'review': REVIEW},
          'champion': {'name': 'boosting', 'cut_off': round(float(CUT['boosting']), 2), 'cost_per_1k': bootstrap_cost(P['boosting'], CUT['boosting'])},
          'challenger': {'name': 'forest', 'cut_off': round(float(CUT['forest']), 2), 'cost_per_1k': bootstrap_cost(P['forest'], CUT['forest'])},
          'rule': 'promote only if the 95% range of the saving is above 0'}
report['decision'] = 'keep champion' if (lo <= 0) else 'promote challenger'          # lo: the paired range from part 3
for k, v in report.items(): print('%-11s %s' % (k, json.dumps(v)))
again = bootstrap_cost(P['boosting'], CUT['boosting'])
print('rerun with the same data hash and seed: %s -> identical %s' % (again, again == report['champion']['cost_per_1k']))`;
const OUT_REPORT = String.raw`eval_set    {"rows": 24000, "frauds": 844, "hash": "1792739de09d"}
seed        0
cost_model  {"missed_fraud": 5000, "review": 200}
champion    {"name": "boosting", "cut_off": 0.04, "cost_per_1k": [43761, [38491, 48404]]}
challenger  {"name": "forest", "cut_off": 0.09, "cost_per_1k": [43128, [38462, 48340]]}
rule        "promote only if the 95% range of the saving is above 0"
decision    "keep champion"
rerun with the same data hash and seed: (43761, [38491, 48404]) -> identical True`;
const PY_AB = String.raw`# 7. Online evaluation: an A/B test needs a sample size up front, and peeking every day breaks it
from scipy.stats import norm
base_rate, lift = 0.20, 0.01                                           # checkout completion 20%, hoping for +1 point
za, zb = norm.ppf(0.975), norm.ppf(0.80)                               # 5% false positives, 80% power
pbar = base_rate + lift / 2
n_arm = int(np.ceil((za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(base_rate * (1 - base_rate) + (base_rate + lift) * (1 - base_rate - lift))) ** 2 / lift ** 2))
print('users needed per arm to detect 20%% -> 21%%: %s (at 1,500 users a day per arm: %d days)' % (format(n_arm, ','), np.ceil(n_arm / 1500)))

def z_test(ca, na, cb, nb):
    p = (ca + cb) / (na + nb); se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    return 2 * (1 - norm.cdf(abs(cb / nb - ca / na) / se))
ab = np.random.default_rng(8)
a = ab.binomial(1, 0.20, n_arm); b = ab.binomial(1, 0.21, n_arm)
print('A/B result: A %.4f, B %.4f, p-value %.4f' % (a.mean(), b.mean(), z_test(a.sum(), n_arm, b.sum(), n_arm)))

days, per_day, sims = 21, 1500, 2000
false_once = false_peek = 0
for _ in range(sims):                                                   # A/A tests: both arms identical, any "win" is false
    ca = np.cumsum(ab.binomial(per_day, 0.20, days)); cb = np.cumsum(ab.binomial(per_day, 0.20, days)); nn = per_day * np.arange(1, days + 1)
    false_once += z_test(ca[-1], nn[-1], cb[-1], nn[-1]) < 0.05
    false_peek += any(z_test(ca[d], nn[d], cb[d], nn[d]) < 0.05 for d in range(days))
print('A/A tests, %d runs: "significant" with one look at the end %.1f%%, stopping at the first daily look under 0.05 %.1f%%'
      % (sims, 100 * false_once / sims, 100 * false_peek / sims))`;
const OUT_AB = String.raw`users needed per arm to detect 20% -> 21%: 25,583 (at 1,500 users a day per arm: 18 days)
A/B result: A 0.2001, B 0.2104, p-value 0.0040
A/A tests, 2000 runs: "significant" with one look at the end 4.6%, stopping at the first daily look under 0.05 25.0%`;
const PY_OPE = String.raw`# 8. Evaluating a new policy on old logs: off-policy evaluation with inverse propensity scoring
op = np.random.default_rng(12)
N = 50000
segment = op.integers(0, 3, N)                                         # 0 students, 1 families, 2 business
TRUE_CLICK = np.array([[0.10, 0.02, 0.03],                             # rows: segment, columns: offer shown
                       [0.03, 0.04, 0.02],
                       [0.02, 0.03, 0.12]])
old_probs = np.array([[0.7, 0.15, 0.15], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])   # old policy depended on segment, and explored a little
shown = np.array([op.choice(3, p=old_probs[s]) for s in segment])
click = op.random(N) < TRUE_CLICK[segment, shown]
new_policy = np.array([0, 1, 2])                                       # new idea: show each segment its own offer

truth = TRUE_CLICK[np.arange(3), new_policy].mean()                    # known only because this is a simulation
matches = shown == new_policy[segment]
naive = click[matches].mean()
ips = np.mean(matches * click / old_probs[segment, shown])
print('old policy click rate in the logs: %.4f' % click.mean())
print('new policy, true click rate (simulator only): %.4f' % truth)
print('naive estimate, average of logs where old choice matched: %.4f (%d of %d logs used)' % (naive, matches.sum(), N))
print('IPS estimate, matches weighted by 1 / old probability:     %.4f' % ips)
boot = [np.mean((matches * click / old_probs[segment, shown])[i]) for i in (op.integers(0, N, N) for _ in range(300))]
print('IPS 95%% range %.4f to %.4f; the largest weight is %.0f, which is why IPS gets noisy when the old policy rarely tried an action'
      % (*np.percentile(boot, [2.5, 97.5]), (1 / old_probs).max()))`;
const OUT_OPE = String.raw`old policy click rate in the logs: 0.0702
new policy, true click rate (simulator only): 0.0867
naive estimate, average of logs where old choice matched: 0.1070 (26628 of 50000 logs used)
IPS estimate, matches weighted by 1 / old probability:     0.0853
IPS 95% range 0.0816 to 0.0892; the largest weight is 10, which is why IPS gets noisy when the old policy rarely tried an action`;
const PY_JUDGE = String.raw`# 9. Evaluating an LLM judge before you trust it: agreement with people, length bias and position bias (stand-in judge)
from sklearn.metrics import cohen_kappa_score
jr = np.random.default_rng(21)
n = 300
human_pass = jr.random(n) < 0.6                                       # people graded 300 support answers
long_answer = jr.random(n) < 0.5
def stand_in_judge(ok, long_):                                         # a made-up judge that likes long answers
    return jr.random() < (0.88 if ok else 0.12 + (0.30 if long_ else 0.0))
judge_pass = np.array([stand_in_judge(o, l) for o, l in zip(human_pass, long_answer)])
print('judge agrees with people on %.1f%% of answers, Cohen kappa %.2f' % (100 * (judge_pass == human_pass).mean(), cohen_kappa_score(human_pass, judge_pass)))
for name, m in [('short', ~long_answer), ('long', long_answer)]:
    print('answers people FAILED, %-5s: judge passed %.0f%%' % (name, 100 * judge_pass[m & ~human_pass].mean()))
print('pass rate: people %.1f%%, judge %.1f%% -> the judge flatters the system' % (100 * human_pass.mean(), 100 * judge_pass.mean()))

pairs = 400                                                            # pairwise: which of two answers is better?
def pairwise(better_first):                                            # the stand-in judge leans towards the first answer
    return jr.random() < (0.80 if better_first else 0.45)              # True = judge picked the better one
one_order = np.array([pairwise(bool(jr.integers(2))) for _ in range(pairs)])
first, second = np.array([pairwise(True) for _ in range(pairs)]), np.array([pairwise(False) for _ in range(pairs)])
consistent = first == second
print('pairwise, one random order: judge picked the better answer %.1f%%' % (100 * one_order.mean()))
print('better answer shown first %.1f%%, shown second %.1f%% -> position bias' % (100 * first.mean(), 100 * second.mean()))
print('ask both orders, keep only consistent verdicts: %.0f%% kept, %.1f%% of those right, the rest counted as ties'
      % (100 * consistent.mean(), 100 * first[consistent].mean()))`;
const OUT_JUDGE = String.raw`judge agrees with people on 82.3% of answers, Cohen kappa 0.63
answers people FAILED, short: judge passed 12%
answers people FAILED, long : judge passed 42%
pass rate: people 59.7%, judge 62.7% -> the judge flatters the system
pairwise, one random order: judge picked the better answer 64.0%
better answer shown first 79.0%, shown second 45.8% -> position bias
ask both orders, keep only consistent verdicts: 48% kept, 75.9% of those right, the rest counted as ties`;
const PY_HONEST = String.raw`# 10. Keeping evaluation honest over time: contamination checks, a refreshed eval set, and where each kind runs
cr = np.random.default_rng(30)
VOCAB = ('order refund delivery size colour cash card return shop parcel courier city week price discount stock '
         'kurta shirt shoes bag sale address phone message invoice warranty exchange damaged late early').split()
def sentence(k=14): return ' '.join(cr.choice(VOCAB, k))
eval_set = [sentence() for _ in range(60)]
train_corpus = [sentence(40) for _ in range(3000)]
leaked = cr.choice(60, 12, replace=False)
for i in leaked: train_corpus[cr.integers(3000)] += ' ' + eval_set[i]   # a scraped FAQ page copied 12 eval questions
def ngrams(text, n=8):
    w = text.split(); return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}
corpus_grams = set().union(*(ngrams(t) for t in train_corpus))
flagged = np.array([len(ngrams(q) & corpus_grams) > 0 for q in eval_set])
print('8-word overlap check: %d of 60 eval questions found in training data; truly leaked %d, caught %d'
      % (flagged.sum(), len(leaked), flagged[leaked].sum()))
memorised = np.isin(np.arange(60), leaked)
correct = np.where(memorised, True, cr.random(60) < 0.6)              # stand-in model: perfect on what it memorised
print('score on all 60: %.0f%% | on the %d clean questions: %.0f%%' % (100 * correct.mean(), (~flagged).sum(), 100 * correct[~flagged].mean()))
fresh = [sentence() for _ in range(20)]                                # new items from last month's real failures
print('eval set v2: %d clean old + %d fresh = %d questions, saved with a hash %s'
      % ((~flagged).sum(), len(fresh), (~flagged).sum() + len(fresh), hashlib.sha256('\n'.join([q for q, f in zip(eval_set, flagged) if not f] + fresh).encode()).hexdigest()[:12]))
for kind, when, what in [('offline', 'before release', 'frozen eval set, cost metric, slices, calibration, CI'),
                         ('online', 'during rollout', 'A/B test with a fixed sample size, guardrail metrics'),
                         ('continuous', 'after release', 'labels as they arrive, judged samples, eval set refresh')]:
    print('%-10s | %-14s | %s' % (kind, when, what))`;
const OUT_HONEST = String.raw`8-word overlap check: 12 of 60 eval questions found in training data; truly leaked 12, caught 12
score on all 60: 72% | on the 48 clean questions: 65%
eval set v2: 48 clean old + 20 fresh = 68 questions, saved with a hash f41a0cb27e34
offline    | before release | frozen eval set, cost metric, slices, calibration, CI
online     | during rollout | A/B test with a fixed sample size, guardrail metrics
continuous | after release  | labels as they arrive, judged samples, eval set refresh`;
const MEVAL_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. Cost of a cut-off: 1,000 transactions hold 30 frauds. A missed fraud costs 5,000 rupees, a review 200.
#     Cut-off A catches 20 frauds and sends 25 honest customers to review; cut-off B catches 26 and reviews 90.
a, b = (30 - 20) * 5000 + 25 * 200, (30 - 26) * 5000 + 90 * 200
print(f'P1 A costs {a:,} rupees, B costs {b:,}: B is cheaper even though it flags more honest people')

# P2. Sample size: checkout completion is 10% and you want to detect +1 point with 5% false positives and 80% power.
#     Use the rule of thumb n = 16 x p(1 - p) / d^2 per arm, with p = 0.105.
n = 16 * 0.105 * 0.895 / 0.01 ** 2
print(f'P2 about {n:,.0f} users per arm; at 2,000 a day per arm that is {math.ceil(n / 2000)} days')

# P3. McNemar: model B is right where A is wrong 40 times, the reverse 20 times. Chi-square with continuity
#     correction (|b - c| - 1)^2 / (b + c) against 3.84?
chi = (abs(40 - 20) - 1) ** 2 / (40 + 20)
print(f'P3 chi-square {chi:.2f} > 3.84, so the difference is significant at 5%')

# P4. IPS by hand: 10 logged visits. The new policy matches the old choice in 3 of them: a click shown with
#     probability 0.5, no click with 0.5, and a click with probability 0.2. Estimate the new policy's click rate.
ips = (1 / 0.5 + 0 + 1 / 0.2) / 10
print(f'P4 IPS = (2 + 0 + 5) / 10 = {ips:.1f}: one rare action carries a weight of 5, so small logs give wild estimates')

# P5. Judge agreement: judge and people agree on 85% of answers. People pass 60%, the judge passes 65%.
#     Chance agreement is 0.6 x 0.65 + 0.4 x 0.35. Cohen kappa?
pe = 0.6 * 0.65 + 0.4 * 0.35
print(f'P5 chance agreement {pe:.2f}, kappa = (0.85 - {pe:.2f}) / (1 - {pe:.2f}) = {(0.85 - pe) / (1 - pe):.2f}')`;
const MEVAL_OUT_PRACTICE = String.raw`P1 A costs 55,000 rupees, B costs 38,000: B is cheaper even though it flags more honest people
P2 about 15,036 users per arm; at 2,000 a day per arm that is 8 days
P3 chi-square 6.02 > 3.84, so the difference is significant at 5%
P4 IPS = (2 + 0 + 5) / 10 = 0.7: one rare action carries a weight of 5, so small logs give wild estimates
P5 chance agreement 0.53, kappa = (0.85 - 0.53) / (1 - 0.53) = 0.68`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['a metric for the decision', PY_DECIDE],
  ['time splits', PY_SPLIT],
  ['real or noise', PY_SIGNIF],
  ['slices', PY_SLICES],
  ['calibration', PY_CALIB],
  ['a reproducible eval report', PY_REPORT],
  ['A/B tests', PY_AB],
  ['off-policy evaluation', PY_OPE],
  ['judging the judge', PY_JUDGE],
  ['keeping evaluation honest', PY_HONEST],
  ['practice: solutions', MEVAL_PY_PRACTICE],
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

const MEVAL_QA = [
  card('1. How do you choose an evaluation metric for a production model?', 'Start from the decision the model drives and what each kind of mistake costs, then pick the metric and the cut-off on validation data. In step 1 a missed fraud cost 5,000 rupees and a review 200: boosting had the best accuracy (0.9856), but forest at its own cut-off cost the least (1,040,400 vs 1,056,400 rupees), and moving boosting’s cut-off from 0.5 to 0.04 cut its cost from 1,542,600 to 1,056,400. Accuracy is almost meaningless at 3.5% fraud.'),
  card('2. Why not use a random train/test split?', 'Production always scores the future, and the world drifts. In step 2 a random split over 24 months gave AUC 0.770, while training on months 1 to 18 and testing on 19 to 24 gave 0.727. Use a time split or walk-forward evaluation (train on a window, test on the next) and group splits when one customer has many rows. Training on only the latest 6 months scored 0.754 here.'),
  card('3. How do you know a new model is really better?', 'Compare both on the same test set with a paired method and report a range, not just a point. In step 3 forest saved 691 rupees per 1,000 transactions, but the 95% range ran from -1,800 to 3,142, so the saving was not proven; McNemar’s test on accuracy found boosting’s edge real (121 vs 31 discordant cases, p = 9.2e-14). Different metrics can disagree, so decide in advance which one decides.'),
  card('4. What is slice-based evaluation and why does it matter?', 'Compute metrics per segment (region, device, new vs existing customers, protected groups), because an average hides failures. In step 4 the model caught 79% of fraud overall but only 40% in slice B, and honest customers in slice A were 3.3 times as likely to be sent to review. Small slices need ranges: 25 frauds gave 20% to 60%. Unequal false positive or true positive rates are what fairness metrics such as equalized odds measure.'),
  card('5. What is calibration and how do you evaluate it?', 'A calibrated model’s 30% happens about 30% of the time. Check a reliability table (predicted vs actual per bin), expected calibration error (ECE) and the Brier score. In step 5 forest predicted 0.709 in its top bin where 0.947 were fraud (ECE 0.0155); isotonic calibration fitted on validation brought ECE to 0.0028 while AUC barely moved (0.9131 to 0.9122). Calibration matters whenever probabilities feed costs, thresholds or other systems.'),
  card('6. What makes an evaluation reproducible?', 'Pin everything: a frozen eval set with a hash, the seed, the code and model versions, the cost model and the decision rule written before the result is known (step 6). The report recorded the eval set hash, both models’ cut-offs and costs with ranges, and the decision "keep champion"; a rerun with the same hash and seed gave identical numbers. Store the report with the model in the registry.'),
  card('7. How do you run an online A/B test correctly?', 'Fix the metric, the minimum effect and the sample size before starting, randomise users, and look once at the end (or use a sequential method built for peeking). In step 7 detecting 20% to 21% needed 25,583 users per arm. In A/A tests with no real difference, one look at the end was "significant" 4.6% of the time, but stopping at the first daily p under 0.05 was "significant" 25.0% of the time. Also watch guardrail metrics such as latency and complaints.'),
  card('8. What is off-policy evaluation?', 'Estimating how a new policy would have done using logs from the old one, without a live test. Inverse propensity scoring weights each log where the old choice matches the new one by 1 / the old probability of that choice (step 8). The naive average of matching logs said 0.1070 against a true 0.0867, because the old policy chose offers by segment; IPS said 0.0853. It needs logged probabilities and some exploration, and gets noisy when rare actions carry large weights.'),
  card('9. How do you evaluate an LLM judge before using it?', 'Have people grade a sample, then measure agreement and kappa, and look for known biases (step 9). The stand-in judge agreed 82.3% with kappa 0.63, but passed 42% of long answers people had failed vs 12% of short ones. In pairwise mode it picked the better answer 79.0% when shown first and 45.8% when shown second; asking both orders and keeping only consistent verdicts fixes much of that. For RAG answers, see 10 RAG Evaluation.'),
  card('10. How do you keep evaluation honest over time?', 'Check for contamination (eval items inside training or prompt data), refresh the eval set with new real failures, and version it (step 10). An 8-word overlap check found all 12 leaked questions; the stand-in model scored 72% overall but 65% on the 48 clean ones. Evaluation runs offline before release, online during rollout and continuously after it, with labels, judged samples and monitoring.'),
];

const MEVAL_PRACTICE_CARDS = [
  card('P1. Cost of a cut-off', '1,000 transactions hold 30 frauds; a missed fraud costs 5,000 rupees and a review 200. Cut-off A catches 20 and reviews 25 honest customers; B catches 26 and reviews 90. Which is cheaper?'),
  card('P2. Sample size', 'Checkout completion is 10% and you want to detect +1 point. Using n = 16 x p(1 - p) / d² with p = 0.105, how many users per arm, and how many days at 2,000 a day per arm?'),
  card('P3. McNemar', 'Model B is right where A is wrong 40 times, the reverse 20 times. Compute (|b - c| - 1)² / (b + c) and compare with 3.84.'),
  card('P4. IPS by hand', '10 logged visits; the new policy matches the old choice in 3: a click with old probability 0.5, no click with 0.5, a click with 0.2. What is the IPS estimate?'),
  card('P5. Judge kappa', 'Judge and people agree on 85% of answers. People pass 60%, the judge 65%. What is the chance agreement and Cohen’s kappa?'),
  card('Say it out loud', 'In one minute: “Your new model beats the old one offline. What would you check before and after shipping it to be sure it is really better?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-model-evaluation',
  code,
  factsTitle: 'Model Evaluation in Production',
  factsFoot: 'Production evaluation starts from the decision and its costs, uses splits that look like the future, reports ranges and paired tests, checks slices and calibration, and writes a reproducible report with the rule decided in advance. Online, A/B tests need a fixed sample size; off-policy evaluation reuses logs. LLM judges must be checked against people, and eval sets must stay free of contamination and be refreshed.',
  steps: [
  {
    label: 'Metric for the decision',
    title: 'Evaluate for the decision: the most accurate fraud model was not the cheapest one',
    kind: 'Concept',
    body: [
      'Three fraud models scored 24,000 test transactions, 3.5% of them fraud. Saying “never fraud” is already <strong>96.48%</strong> accurate and costs 4,220,000 rupees. A missed fraud costs <strong>5,000</strong> rupees and a manual review <strong>200</strong>.',
      'Boosting had the best accuracy (<strong>0.9856</strong>). At the default cut-off of 0.5 it cost 1,542,600 rupees; at a cut-off of <strong>0.04</strong>, chosen on validation data, it cost <strong>1,056,400</strong>.',
      'Forest at its own cut-off (0.09) cost <strong>1,040,400</strong>, the lowest of all, with lower accuracy. Pick the metric from the decision and its costs, and choose the cut-off on validation data, never on the test set.',
    ],
    example: { title: 'Start from the decision', steps: [
      'What action does a score trigger?',
      'What does each mistake cost?',
      'Metric: cost, recall at a review budget',
      'Cut-off chosen on validation',
    ] },
    note: { title: 'In practice', text: 'Agree the cost of each error with the business before training. When costs are hard to price, fix a constraint instead, such as “review at most 4% of transactions”, and maximise fraud caught under it.' },
    plain: [
      { term: 'cost-sensitive metric', means: 'Errors weighted by what they cost.', everyday: 'A missed fire costs more than a false alarm.', ai: '5,000 vs 200 rupees.' },
      { term: 'cut-off', means: 'Score above which you act.', everyday: 'The pass mark.', ai: '0.04, not 0.5.' },
      { term: 'validation set', means: 'Data for tuning choices.', everyday: 'A practice round.', ai: 'Picks the cut-off.' },
    ],
    lines: part(1),
    facts: [
      { label: '"Never fraud" accuracy', value: '0.9648' },
      { label: 'Boosting at 0.5', value: '1,542,600 rupees' },
      { label: 'Boosting at 0.04', value: '1,056,400 rupees' },
      { label: 'Forest at 0.09', value: '1,040,400 rupees', hot: true },
    ],
    view: () => row(
      table({ title: 'cost on 24,000 test transactions', cols: ['accuracy', 'cost at 0.5', 'cost at own cut-off'],
        rows: [['0.9765', '2,724,000', '1,819,600'], ['0.9819', '2,103,000', '1,040,400'], ['0.9856', '1,542,600', '1,056,400']],
        lead: (i) => ['logistic', 'forest', 'boosting'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_DECIDE, 'python', 'metric_for_decision.py'), output(OUT_DECIDE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Time splits',
    title: 'Split like production: a random split scores the past, a time split scores the future',
    kind: 'Step',
    body: [
      'Production always scores <strong>new</strong> data, and habits change. In a simulated 24-month history where the link between features and the label shifts slowly, a random split over all months gave AUC <strong>0.770</strong>.',
      'Training on months 1 to 18 and testing on months 19 to 24, as in real life, gave <strong>0.727</strong>. The random split had quietly let the model see the future. Training only on the latest 6 months scored <strong>0.754</strong>: recent data can beat more data.',
      '<strong>Walk-forward</strong> evaluation repeats this: train on a window, test on the next 3 months, move forward. It gave 0.796, 0.768, 0.763 and 0.767, which also shows how much a single number can vary.',
    ],
    example: { title: 'Choose the split', steps: [
      'Time order: train past, test future',
      'Group: one customer on one side',
      'Walk-forward for a range',
      'Random only for stable data',
    ] },
    note: { title: 'In practice', text: 'Leave a gap between train and test equal to the label delay, so features never use information from after the prediction date. The 05 Model Evaluation lesson covers the basic split; this is how production teams do it.' },
    plain: [
      { term: 'time split', means: 'Train on older, test on newer.', everyday: 'Practising on last year’s papers.', ai: 'Months 1-18 vs 19-24.' },
      { term: 'walk-forward', means: 'Repeated time splits moving on.', everyday: 'A weekly rehearsal.', ai: 'Four AUCs.' },
      { term: 'look-ahead leak', means: 'Using information from the future.', everyday: 'Betting after the match ends.', ai: '0.770 vs 0.727.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Random split AUC', value: '0.770' },
      { label: 'Time split AUC', value: '0.727', hot: true },
      { label: 'Latest 6 months only', value: '0.754' },
      { label: 'Walk-forward range', value: '0.763-0.796' },
    ],
    view: () => row(
      table({ title: 'same data, different splits', cols: ['AUC'],
        rows: [['0.770'], ['0.727'], ['0.754'], ['0.796'], ['0.767']],
        lead: (i) => ['random over 24 months', 'train 1-18, test 19-24', 'train 13-18, test 19-24', 'walk-forward 1-6 → 7-9', 'walk-forward 10-15 → 16-18'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SPLIT, 'python', 'time_split.py'), output(OUT_SPLIT, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Real or noise',
    title: 'Is the winner really better? A paired bootstrap and McNemar on the same test set',
    kind: 'Step',
    body: [
      'Forest looked 691 rupees cheaper per 1,000 transactions. A <strong>paired bootstrap</strong> resamples the test rows 1,000 times and scores both models on the same sample each time. The 95% range ran from <strong>-1,800 to 3,142</strong>: forest won in only 70% of resamples.',
      'So the saving is <strong>not proven</strong>; a different month could reverse it. Always report a range, and compare models on the same rows, so the noise of the rows cancels out.',
      'For accuracy, <strong>McNemar’s test</strong> looks only at rows where the models disagree: boosting was right where forest was wrong 121 times, the reverse 31 times, p = <strong>9.2e-14</strong>. That gap is real. Metrics can disagree, so decide in advance which one decides.',
    ],
    example: { title: 'Comparing two models', steps: [
      'Same test rows for both',
      'Paired bootstrap for any metric',
      'McNemar for right or wrong',
      'Decide the deciding metric first',
    ] },
    note: { title: 'In practice', text: 'Put the range in every model comparison you present. If the range includes zero, say “no proven difference” and prefer the simpler, cheaper or already-deployed model.' },
    plain: [
      { term: 'paired bootstrap', means: 'Resample rows, score both models.', everyday: 'Re-running the race many times with the same runners.', ai: '-1,800 to 3,142.' },
      { term: 'McNemar test', means: 'Compare disagreements only.', everyday: 'Counting only questions one student got and the other missed.', ai: '121 vs 31.' },
      { term: 'confidence range', means: 'Where the true value likely is.', everyday: 'Give or take.', ai: '95% range.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Forest saving', value: '691 per 1,000' },
      { label: '95% range', value: '-1,800 to 3,142', hot: true },
      { label: 'Discordant pairs', value: '121 vs 31' },
      { label: 'McNemar p', value: '9.2e-14' },
    ],
    view: () => row(
      table({ title: 'two questions, two answers', cols: ['result', 'verdict'],
        rows: [['691 (-1,800 to 3,142)', 'not proven'], ['121 vs 31, p 9.2e-14', 'real']],
        lead: (i) => ['cost saving per 1,000', 'accuracy gap'][i], rowTone: (i) => (i === 0 ? 'hot' : 'keep') }),
      col(codeBox(PY_SIGNIF, 'python', 'real_or_noise.py'), output(OUT_SIGNIF, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Slices',
    title: 'Slices: one overall number hid a group with half the fraud caught and one reviewed 3.3 times as often',
    kind: 'Step',
    body: [
      'Overall the model caught <strong>79%</strong> of fraud and sent <strong>3.5%</strong> of honest customers to review. Split by segment, the picture changed.',
      'In slice B it caught only <strong>40%</strong> of fraud. But slice B had only 25 frauds, so the 95% range was <strong>20% to 60%</strong>: small slices need ranges before anyone acts. In slice A, honest customers were sent to review <strong>8.6%</strong> of the time, <strong>3.3 times</strong> as often as everyone else.',
      'Unequal error rates between groups are what <strong>fairness metrics</strong> measure: equal opportunity compares true positive rates, equalized odds compares both true and false positive rates.',
    ],
    example: { title: 'Slices to check', steps: [
      'Business segments',
      'New vs existing users',
      'Device, region, language',
      'Protected groups (fairness)',
    ] },
    note: { title: 'In practice', text: 'Agree the important slices before evaluating and report them every time, with counts and ranges. The safety section (17) goes deeper into fairness metrics and what to do about gaps.' },
    plain: [
      { term: 'slice', means: 'A subgroup of the test data.', everyday: 'One class in a school.', ai: 'slice A, slice B.' },
      { term: 'false positive rate', means: 'Share of honest cases flagged.', everyday: 'Innocent people stopped at the gate.', ai: '8.6% vs 3.5%.' },
      { term: 'equalized odds', means: 'Same error rates across groups.', everyday: 'The same rules for every team.', ai: 'TPR and FPR.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Fraud caught overall', value: '79%' },
      { label: 'Slice B caught', value: '40% (20-60%)', hot: true },
      { label: 'Slice A reviews', value: '8.6%' },
      { label: 'Slice A vs rest', value: '3.3x' },
    ],
    view: () => row(
      table({ title: 'boosting by slice', cols: ['frauds', 'caught', 'honest reviewed'],
        rows: [['844', '79%', '3.5%'], ['200', '82%', '8.6%'], ['25', '40%', '0.7%']],
        lead: (i) => ['all', 'slice A', 'slice B'][i], rowTone: (i) => (i === 0 ? '' : 'drop') }),
      col(codeBox(PY_SLICES, 'python', 'slices.py'), output(OUT_SLICES, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Calibration',
    title: 'Calibration: when the model says 30%, does it happen 30% of the time? Measure it, then fix it',
    kind: 'Step',
    body: [
      'A <strong>reliability table</strong> groups predictions into bins and compares the average prediction with what actually happened. Forest’s top bin predicted <strong>0.709</strong> where <strong>0.947</strong> were fraud: it was far too timid.',
      '<strong>Expected calibration error</strong> (ECE) averages those gaps weighted by bin size: forest 0.0155, boosting 0.0031. The <strong>Brier score</strong> measures probability error overall: 0.0152 and 0.0126.',
      '<strong>Isotonic calibration</strong>, fitted on validation data, brought forest’s ECE to <strong>0.0028</strong> and Brier to 0.0131. AUC moved only from 0.9131 to 0.9122: calibration fixes the numbers, not the ranking.',
    ],
    example: { title: 'Calibration tools', steps: [
      'Reliability table or curve',
      'ECE and Brier score',
      'Platt (sigmoid) scaling',
      'Isotonic regression',
    ] },
    note: { title: 'In practice', text: 'Calibrate on held-out data with CalibratedClassifierCV (in scikit-learn 1.10, wrap a fitted model in FrozenEstimator). Recheck calibration after every retrain and in monitoring, because drift breaks it first.' },
    plain: [
      { term: 'calibration', means: 'Probabilities that match reality.', everyday: 'A forecast you can trust.', ai: '0.709 vs 0.947.' },
      { term: 'ECE', means: 'Average gap, predicted vs actual.', everyday: 'How far off the forecasts were on average.', ai: '0.0155 → 0.0028.' },
      { term: 'isotonic regression', means: 'A step curve that fixes scores.', everyday: 'Re-marking a too-strict exam.', ai: 'Fitted on validation.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Forest top bin', value: '0.709 vs 0.947' },
      { label: 'Forest ECE', value: '0.0155' },
      { label: 'After isotonic', value: '0.0028', hot: true },
      { label: 'AUC', value: '0.9131 → 0.9122' },
    ],
    view: () => row(
      table({ title: 'calibration', cols: ['ECE', 'Brier', 'top bin: predicted vs actual'],
        rows: [['0.0155', '0.0152', '0.709 vs 0.947'], ['0.0031', '0.0126', '0.864 vs 0.918'], ['0.0028', '0.0131', '0.887 vs 0.866']],
        lead: (i) => ['forest', 'boosting', 'forest + isotonic'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_CALIB, 'python', 'calibration.py'), output(OUT_CALIB, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Eval report',
    title: 'A reproducible evaluation report: pinned data and seed, ranges, and a rule written before the result',
    kind: 'Step',
    body: [
      'An evaluation others can trust records <strong>what was evaluated on</strong> (24,000 rows, 844 frauds, data hash 1792739de09d), the <strong>seed</strong>, the <strong>cost model</strong>, each model’s cut-off and cost with a range, and the <strong>decision rule</strong>.',
      'The rule, written first, was “promote only if the 95% range of the saving is above 0”. The champion cost <strong>43,761</strong> rupees per 1,000 transactions (38,491 to 48,404), the challenger <strong>43,128</strong> (38,462 to 48,340). Decision: <strong>keep champion</strong>.',
      'A rerun with the same data hash and seed gave <strong>identical</strong> numbers. Writing the rule first stops anyone from picking whichever metric makes their model win.',
    ],
    example: { title: 'An eval report holds', steps: [
      'Eval set hash and size',
      'Seed, code and model versions',
      'Metrics with ranges, by slice',
      'Rule and decision',
    ] },
    note: { title: 'In practice', text: 'Log the report as an artifact on the run in MLflow and attach it to the registered model version, so anyone can see why a version was promoted. Keep the eval set versioned with DVC.' },
    plain: [
      { term: 'champion', means: 'The model in production now.', everyday: 'The title holder.', ai: 'boosting.' },
      { term: 'challenger', means: 'The candidate to replace it.', everyday: 'The contender.', ai: 'forest.' },
      { term: 'pre-registered rule', means: 'Decided before seeing results.', everyday: 'Agreeing the rules before the match.', ai: 'Range above 0.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Eval set hash', value: '1792739de09d' },
      { label: 'Champion cost', value: '43,761 per 1,000' },
      { label: 'Challenger cost', value: '43,128 per 1,000' },
      { label: 'Decision', value: 'keep champion', hot: true },
    ],
    view: () => row(
      table({ title: 'champion vs challenger', cols: ['cut-off', 'cost per 1,000', '95% range'],
        rows: [['0.04', '43,761', '38,491-48,404'], ['0.09', '43,128', '38,462-48,340']],
        lead: (i) => ['boosting (champion)', 'forest (challenger)'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_REPORT, 'python', 'eval_report.py'), output(OUT_REPORT, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'A/B tests',
    title: 'Online evaluation: an A/B test needs its sample size up front, and daily peeking breaks it',
    kind: 'Step',
    body: [
      'Offline numbers are a forecast; an <strong>A/B test</strong> measures real users. Users are split at random, and the metric, the smallest effect worth detecting and the <strong>sample size</strong> are fixed first. To see checkout completion move from 20% to 21% with 5% false positives and 80% power needs <strong>25,583 users per arm</strong>, about 18 days at 1,500 a day.',
      'The simulated test ended with A 0.2001, B 0.2104, p = <strong>0.0040</strong>.',
      'In <strong>A/A tests</strong>, where both arms are identical, one look at the end was “significant” <strong>4.6%</strong> of the time, as designed. Stopping at the first day p fell under 0.05 was “significant” <strong>25.0%</strong> of the time. Peeking turns noise into wins.',
    ],
    example: { title: 'A sound A/B test', steps: [
      'Metric and guardrails fixed first',
      'Sample size from the minimum effect',
      'Random split by user',
      'One look, or a sequential method',
    ] },
    note: { title: 'In practice', text: 'Run an A/A test first to check the split and logging. Add guardrail metrics (latency, errors, complaints) that can stop a test. If you must look early, use a method designed for it, such as sequential tests or always-valid p-values.' },
    plain: [
      { term: 'A/B test', means: 'Random split, compare outcomes.', everyday: 'Two shop layouts, same week.', ai: '25,583 per arm.' },
      { term: 'statistical power', means: 'Chance of detecting a real effect.', everyday: 'A strong enough magnifying glass.', ai: '80%.' },
      { term: 'peeking', means: 'Stopping when p first looks good.', everyday: 'Ending the match while you lead.', ai: '25.0% false wins.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Users per arm', value: '25,583' },
      { label: 'A/B p-value', value: '0.0040' },
      { label: 'A/A, one look', value: '4.6% false wins' },
      { label: 'A/A, peeking daily', value: '25.0%', hot: true },
    ],
    view: () => row(
      table({ title: 'A/A tests (no real difference)', cols: ['"significant"'],
        rows: [['4.6%'], ['25.0%']],
        lead: (i) => ['one look at day 21', 'stop at first p < 0.05'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_AB, 'python', 'ab_test.py'), output(OUT_AB, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Off-policy',
    title: 'Evaluating a new policy on old logs: off-policy evaluation with inverse propensity scoring',
    kind: 'Step',
    body: [
      'An offers system logged 50,000 visits: the segment, the offer shown, the <strong>probability</strong> the old policy had of showing it, and the click. A new policy would show each segment its own offer. Can the logs say how it would do, without a live test?',
      'The naive answer, averaging clicks where the old choice matched the new one, said <strong>0.1070</strong>. The true rate, known only because this is a simulator, was <strong>0.0867</strong>. The old policy showed offers by segment, so the matching logs were not a fair sample.',
      '<strong>Inverse propensity scoring</strong> (IPS) weights each matching log by 1 / the old probability, and said <strong>0.0853</strong> (95% range 0.0816 to 0.0892). It needs logged probabilities and some exploration; rare actions get big weights and make it noisy.',
    ],
    example: { title: 'Off-policy evaluation needs', steps: [
      'Logged action probabilities',
      'Some exploration in the old policy',
      'IPS or doubly robust estimates',
      'An A/B test to confirm',
    ] },
    note: { title: 'In practice', text: 'Recommenders, ads and pricing teams use this to screen many ideas cheaply before an A/B test. If your system does not log the probability of each choice, start logging it now; without it, old logs cannot evaluate new policies.' },
    plain: [
      { term: 'policy', means: 'The rule that picks an action.', everyday: 'A waiter’s way of suggesting dishes.', ai: 'Which offer to show.' },
      { term: 'propensity', means: 'Chance the old policy chose it.', everyday: 'How often that dish was suggested.', ai: '0.1 to 0.8.' },
      { term: 'IPS', means: 'Reweight logs by 1 / propensity.', everyday: 'Giving rare voices more weight in a survey.', ai: '0.0853 vs 0.0867.' },
    ],
    lines: part(8),
    facts: [
      { label: 'True rate (simulator)', value: '0.0867' },
      { label: 'Naive estimate', value: '0.1070' },
      { label: 'IPS estimate', value: '0.0853', hot: true },
      { label: 'Largest weight', value: '10' },
    ],
    view: () => row(
      table({ title: 'estimating the new policy', cols: ['click rate'],
        rows: [['0.0867'], ['0.1070'], ['0.0853']],
        lead: (i) => ['truth (simulator only)', 'naive: matching logs', 'IPS'][i], rowTone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_OPE, 'python', 'off_policy.py'), output(OUT_OPE, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Judging the judge',
    title: 'Evaluating an LLM judge before trusting it: agreement with people, length bias and position bias',
    kind: 'Step',
    body: [
      'Before an <strong>LLM judge</strong> grades your system, grade a sample yourself. People graded 300 support answers; the stand-in judge agreed on <strong>82.3%</strong>, with <strong>Cohen’s kappa 0.63</strong>, which corrects agreement for chance.',
      'Among answers people failed, the judge passed <strong>42%</strong> of long ones and <strong>12%</strong> of short ones: <strong>length bias</strong>. Its pass rate (62.7%) was above people’s (59.7%), so it flattered the system.',
      'Comparing two answers, it picked the better one <strong>79.0%</strong> of the time when it came first and <strong>45.8%</strong> when it came second: <strong>position bias</strong>. Asking both orders and keeping only consistent verdicts kept 48% of pairs, 75.9% of them right; the rest count as ties.',
    ],
    example: { title: 'Check a judge for', steps: [
      'Agreement and kappa with people',
      'Length and style bias',
      'Position bias: swap the order',
      'Drift when the judge model changes',
    ] },
    note: { title: 'In practice', text: 'Keep a human-graded set of 100 to 300 cases to recheck the judge whenever its prompt or model changes, and pin the judge model version. 10 RAG Evaluation covers judging RAG answers (faithfulness, relevance) in detail.' },
    plain: [
      { term: 'LLM judge', means: 'A model that grades outputs.', everyday: 'An assistant examiner.', ai: '82.3% agreement.' },
      { term: 'Cohen’s kappa', means: 'Agreement beyond chance.', everyday: 'Do two referees really agree?', ai: '0.63.' },
      { term: 'position bias', means: 'Prefers whatever comes first.', everyday: 'Voting for the first name on the list.', ai: '79.0% vs 45.8%.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Agreement', value: '82.3%' },
      { label: 'Kappa', value: '0.63' },
      { label: 'Long failed answers passed', value: '42% vs 12%', hot: true },
      { label: 'Position', value: '79.0% vs 45.8%' },
    ],
    view: () => row(
      table({ title: 'stand-in judge vs people', cols: ['result'],
        rows: [['82.3%, kappa 0.63'], ['12%'], ['42%'], ['79.0% / 45.8%'], ['48% kept, 75.9% right']],
        lead: (i) => ['agreement', 'failed short answers passed', 'failed long answers passed', 'better first / second', 'both orders, consistent only'][i], rowTone: (i) => (i === 2 || i === 3 ? 'drop' : i === 4 ? 'keep' : '') }),
      col(codeBox(PY_JUDGE, 'python', 'judge_the_judge.py'), output(OUT_JUDGE, { title: 'Output', tone: (i) => (i === 2 || i === 5 ? 'drop' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Keep it honest',
    title: 'Keeping evaluation honest over time: contamination checks, refreshed eval sets, and where each kind runs',
    kind: 'Step',
    body: [
      '<strong>Contamination</strong> means eval items have leaked into training or prompt data, so the model can recall answers instead of working them out. A scraped FAQ copied 12 of 60 eval questions into the training corpus. An <strong>8-word overlap</strong> check flagged exactly those 12.',
      'The stand-in model scored <strong>72%</strong> on all 60 but <strong>65%</strong> on the 48 clean ones. The clean number is the honest one.',
      'Eval set v2 kept the 48 clean questions and added <strong>20 fresh</strong> ones from last month’s real failures, saved with a hash. Evaluation runs <strong>offline</strong> before release, <strong>online</strong> during rollout and <strong>continuously</strong> after it.',
    ],
    example: { title: 'Eval set hygiene', steps: [
      'Check overlap with training data',
      'Report clean-only scores',
      'Add real failures regularly',
      'Version and hash every set',
    ] },
    note: { title: 'Interview tip', text: 'Cover choosing a metric from the decision and its costs, cut-offs on validation, time and group splits, paired bootstrap and McNemar, slices and fairness, calibration with ECE and isotonic, reproducible reports with pre-set rules, A/B sample size and peeking, off-policy evaluation with IPS, checking LLM judges for bias, and contamination.' },
    plain: [
      { term: 'contamination', means: 'Test items seen in training.', everyday: 'Exam questions leaked beforehand.', ai: '12 of 60.' },
      { term: 'n-gram overlap', means: 'Shared runs of words.', everyday: 'Spotting copied sentences.', ai: '8-word check.' },
      { term: 'eval set refresh', means: 'Adding new, real cases.', everyday: 'Updating the question bank.', ai: '+20 fresh.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Leaked questions', value: '12 of 60' },
      { label: 'Caught by overlap', value: '12' },
      { label: 'Score all vs clean', value: '72% vs 65%', hot: true },
      { label: 'Eval set v2', value: '68 questions' },
    ],
    view: () => row(
      col(
        table({ title: 'where evaluation runs', cols: ['when', 'what'],
          rows: [['before release', 'frozen set, costs, slices, calibration'], ['during rollout', 'A/B test, guardrails'], ['after release', 'labels, judged samples, refresh']],
          lead: (i) => ['offline', 'online', 'continuous'][i] }),
        callout('Choose the metric from the decision, split like production, report ranges and paired tests, check slices and calibration, write the rule before the result, test online with a fixed sample size, check your judge, and keep eval sets clean and fresh.', 'hot'),
      ),
      col(codeBox(PY_HONEST, 'python', 'keep_it_honest.py'), output(OUT_HONEST, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Model Evaluation in Production',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 3 and 7 come up most: choosing a metric from costs, time splits, telling a real win from noise, and running an A/B test without peeking. Expect a follow-up on calibration or on how you would check an LLM judge.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe evaluation around a real launch: a cost model agreed with the business, a frozen time-based eval set versioned with a hash, a report with ranges and slices logged to the model registry, a gate written before the run, a shadow or A/B test with a fixed sample size and guardrails, and for LLM features a human-checked judge and an eval set refreshed with production failures.' },
    view: () => row(col(...MEVAL_QA.slice(0, 5)), col(...MEVAL_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is the cost of a cut-off; 2 is sample size; 3 is McNemar; 4 is IPS by hand; 5 is judge kappa.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Evaluate a model of yours like a production team: write down the cost of each error, pick the cut-off on validation, use a time split, compare with a baseline using a paired bootstrap, report three slices and a reliability table, and save everything in one report with the data hash and a rule you wrote first.' },
    lines: part(11),
    view: () => row(
      col(...MEVAL_PRACTICE_CARDS),
      col(
        codeBox(MEVAL_PY_PRACTICE, 'python', 'practice.py'),
        output(MEVAL_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
