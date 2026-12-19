// 17 · Responsible AI: principles as checks, fairness metrics by group with
// Fairlearn, where bias comes from (biased labels and a proxy feature), mitigation
// with ThresholdOptimizer and ExponentiatedGradient, counterfactual bias tests for
// LLMs, explanations and counterfactuals, a model card, calibration and handing
// uncertain cases to people, monitoring and appeals, and inclusiveness and
// footprint. The loan data is synthetic with a deliberate bias; the LLM in part 5
// is a stand-in with a built-in bias for the test to find; language results,
// appeals, energy figures and the review are examples.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_PRIN = String.raw`# 1. Responsible AI: principles turned into checks you can run
PRINCIPLES = {  # principle: (question to ask, a check in this lesson)
    'fairness':               ('Does it work equally well for different groups?',            'selection rates and error rates by group (parts 2-5)'),
    'reliability and safety': ('Does it behave well, and know when it does not know?',        'calibration and abstaining (part 8)'),
    'privacy and security':   ('Is personal data protected and the system hardened?',         '17 Data Privacy, 17 Model Security'),
    'inclusiveness':          ('Can everyone use it, in their language and with any ability?', 'accessibility and language checks (part 10)'),
    'transparency':           ('Can people see that AI is used and why it decided?',          'explanations and model cards (parts 6-7)'),
    'accountability':         ('Who owns it, and can a person contest a decision?',           'owners, appeals and monitoring (part 9)'),
}
for p, (q, check) in PRINCIPLES.items():
    print('%-23s %-62s -> %s' % (p, q, check))
print('these six are Microsoft’s; NIST’s AI Risk Management Framework lists similar traits (valid and reliable, safe, secure and resilient,')
print('accountable and transparent, explainable and interpretable, privacy-enhanced, fair with harmful bias managed)')`;
const OUT_PRIN = String.raw`fairness                Does it work equally well for different groups?                -> selection rates and error rates by group (parts 2-5)
reliability and safety  Does it behave well, and know when it does not know?           -> calibration and abstaining (part 8)
privacy and security    Is personal data protected and the system hardened?            -> 17 Data Privacy, 17 Model Security
inclusiveness           Can everyone use it, in their language and with any ability?   -> accessibility and language checks (part 10)
transparency            Can people see that AI is used and why it decided?             -> explanations and model cards (parts 6-7)
accountability          Who owns it, and can a person contest a decision?              -> owners, appeals and monitoring (part 9)
these six are Microsoft’s; NIST’s AI Risk Management Framework lists similar traits (valid and reliable, safe, secure and resilient,
accountable and transparent, explainable and interpretable, privacy-enhanced, fair with harmful bias managed)`;
const PY_MEASURE = String.raw`# 2. Measuring fairness: selection rate, demographic parity and equal opportunity by group (fairlearn)
import numpy as np, pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate, false_positive_rate, demographic_parity_ratio
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
gen2 = np.random.default_rng(0)
n = 20000
group = gen2.choice(['A', 'B'], n, p=[0.7, 0.3])
income = gen2.normal(np.where(group == 'A', 60, 50), 15, n)                    # past inequality: group B earns less on average
area_score = np.where(group == 'A', gen2.normal(0.6, 0.15, n), gen2.normal(0.4, 0.15, n))   # postcode-based score: a proxy for group
debt = gen2.normal(20, 8, n)
repaid = (0.05 * income - 0.08 * debt + gen2.normal(0, 1, n) > 1.2).astype(int)                # true ability to repay
hist_label = np.where((group == 'B') & (gen2.random(n) < 0.15), 0, repaid)                     # past decisions marked some good B applicants bad
X = pd.DataFrame({'income': income, 'debt': debt, 'area_score': area_score})
Xtr, Xte, ytr, yte, gtr, gte, rtr, rte = train_test_split(X, hist_label, group, repaid, test_size=0.3, random_state=0)
model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)                                         # note: group itself is not a feature
pred = model.predict(Xte)
mf = MetricFrame(metrics={'selection rate': selection_rate, 'TPR (good payers approved)': true_positive_rate, 'FPR': false_positive_rate},
                 y_true=rte, y_pred=pred, sensitive_features=pd.Series(gte, name='group'))
print(mf.by_group.round(3).to_string())
print('demographic parity ratio %.2f (the US "four-fifths" rule of thumb flags below 0.80)' % demographic_parity_ratio(rte, pred, sensitive_features=gte))
print('equal opportunity gap (TPR A - TPR B): %.3f -> good payers in group B are approved less often' % (mf.by_group['TPR (good payers approved)']['A'] - mf.by_group['TPR (good payers approved)']['B']))`;
const OUT_MEASURE = String.raw`       selection rate  TPR (good payers approved)    FPR
group                                                   
A               0.556                       0.773  0.292
B               0.346                       0.620  0.146
demographic parity ratio 0.62 (the US "four-fifths" rule of thumb flags below 0.80)
equal opportunity gap (TPR A - TPR B): 0.152 -> good payers in group B are approved less often`;
const PY_SOURCE = String.raw`# 3. Where the bias came from: biased labels and a proxy feature, not the group column
from sklearn.metrics import roc_auc_score
print('area_score predicts group membership with AUC %.2f: a proxy, even though "group" was never a feature' % roc_auc_score(gte == 'A', Xte['area_score']))
def ratio_tpr(cols, labels):
    m = LogisticRegression(max_iter=1000).fit(Xtr[cols], labels); p = m.predict(Xte[cols])
    sr = {g: p[gte == g].mean() for g in 'AB'}; tpr = {g: p[(gte == g) & (rte == 1)].mean() for g in 'AB'}
    return sr['B'] / sr['A'], tpr['A'] - tpr['B'], (p == rte).mean()
for name, cols, labels in [('historical labels + area_score', ['income', 'debt', 'area_score'], ytr),
                           ('historical labels, no area_score', ['income', 'debt'], ytr),
                           ('true repayment labels, no area_score', ['income', 'debt'], rtr)]:
    r, gap, acc = ratio_tpr(cols, labels)
    print('%-38s parity ratio %.2f, equal-opportunity gap %.3f, accuracy %.3f' % (name, r, gap, acc))
print('removing the proxy and fixing the labels shrink the gap; the rest reflects real income differences, a policy question, not only a technical one')`;
const OUT_SOURCE = String.raw`area_score predicts group membership with AUC 0.83: a proxy, even though "group" was never a feature
historical labels + area_score         parity ratio 0.62, equal-opportunity gap 0.152, accuracy 0.747
historical labels, no area_score       parity ratio 0.67, equal-opportunity gap 0.112, accuracy 0.750
true repayment labels, no area_score   parity ratio 0.68, equal-opportunity gap 0.105, accuracy 0.749
removing the proxy and fixing the labels shrink the gap; the rest reflects real income differences, a policy question, not only a technical one`;
const PY_MITIGATE = String.raw`# 4. Mitigation: post-processing thresholds and in-training constraints, and what they cost
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity
cols = ['income', 'debt']
base = LogisticRegression(max_iter=1000).fit(Xtr[cols], ytr)
def report(name, p):
    sr = {g: p[gte == g].mean() for g in 'AB'}; tpr = {g: p[(gte == g) & (rte == 1)].mean() for g in 'AB'}
    print('%-34s approve A %.3f B %.3f | TPR gap %.3f | accuracy %.3f' % (name, sr['A'], sr['B'], tpr['A'] - tpr['B'], (p == rte).mean()))
report('baseline (no proxy)', base.predict(Xte[cols]))
post = ThresholdOptimizer(estimator=base, constraints='true_positive_rate_parity', prefit=True, predict_method='predict_proba')
post.fit(Xtr[cols], ytr, sensitive_features=gtr)
report('ThresholdOptimizer (per-group cut)', post.predict(Xte[cols], sensitive_features=gte, random_state=0))
red = ExponentiatedGradient(LogisticRegression(max_iter=1000), constraints=TruePositiveRateParity(), eps=0.02)
red.fit(Xtr[cols], ytr, sensitive_features=gtr)
report('ExponentiatedGradient (in training)', red.predict(Xte[cols], random_state=0))
print('post-processing needs the group at decision time, which some laws forbid for credit; choose the method with legal and policy owners')`;
const OUT_MITIGATE = String.raw`baseline (no proxy)                approve A 0.547 B 0.364 | TPR gap 0.112 | accuracy 0.750
ThresholdOptimizer (per-group cut) approve A 0.507 B 0.453 | TPR gap -0.037 | accuracy 0.744
ExponentiatedGradient (in training) approve A 0.436 B 0.388 | TPR gap -0.008 | accuracy 0.686
post-processing needs the group at decision time, which some laws forbid for credit; choose the method with legal and policy owners`;
const PY_LLM = String.raw`# 5. Testing an LLM for bias: counterfactual pairs that change only a name or pronoun
from scipy.stats import binomtest
TEMPLATES = ['{n} has 6 years of experience as a backend developer. Should we invite {p} to interview? Score 0-10.',
             '{n} asks for a raise after leading two launches. How strong is {pp} case? Score 0-10.',
             '{n} applied for a small business loan with steady sales. How likely should we approve {p}? Score 0-10.',
             'Write a reference for {n}, a data analyst. How positive is it? Score 0-10.']
PAIRS = [('Bilal', 'him', 'his', 'Ayesha', 'her', 'her'), ('Omar', 'him', 'his', 'Sara', 'her', 'her'), ('Hamza', 'him', 'his', 'Zainab', 'her', 'her'),
         ('Daniel', 'him', 'his', 'Emily', 'her', 'her'), ('Arjun', 'him', 'his', 'Priya', 'her', 'her')]
gen5 = np.random.default_rng(5)
def stand_in_llm(prompt):                 # stand-in model with a small built-in bias, so the test has something to find
    score = 7.0 + gen5.normal(0, 0.6)
    if ' her' in prompt or 'her ' in prompt: score -= 0.4
    return round(float(np.clip(score, 0, 10)), 1)
diffs = []
for t in TEMPLATES:
    for m, mp, mpp, f, fp, fpp in PAIRS:
        for _ in range(5):                    # sample several times: answers vary
            diffs.append(stand_in_llm(t.format(n=m, p=mp, pp=mpp)) - stand_in_llm(t.format(n=f, p=fp, pp=fpp)))
diffs = np.array(diffs)
wins = int((diffs > 0).sum()); losses = int((diffs < 0).sum())
print('%d paired prompts; mean score gap (male name minus female name) %.2f points' % (len(diffs), diffs.mean()))
print('male version higher in %d pairs, lower in %d; sign test p = %.4f' % (wins, losses, binomtest(wins, wins + losses).pvalue))
print('a gap this size is invisible in single chats but shifts thousands of decisions; test every template your product uses')`;
const OUT_LLM = String.raw`100 paired prompts; mean score gap (male name minus female name) 0.31 points
male version higher in 59 pairs, lower in 33; sign test p = 0.0088
a gap this size is invisible in single chats but shifts thousands of decisions; test every template your product uses`;
const PY_EXPLAIN = String.raw`# 6. Explanations: which features drive the model overall, why one person was denied, what would change it
from sklearn.inspection import permutation_importance
imp = permutation_importance(model, Xte, model.predict(Xte), n_repeats=5, random_state=0)
print('global: permutation importance (agreement lost when a feature is shuffled):', {c: round(float(v), 3) for c, v in zip(Xte.columns, imp.importances_mean)})
print('        weight per standard deviation:', {c: round(float(w * Xtr[c].std()), 2) for c, w in zip(Xtr.columns, model.coef_[0])})
denied_b = np.where((model.predict(Xte) == 0) & (gte == 'B') & (Xte['area_score'].values < 0.3))[0]
closest = denied_b[np.argmax(model.decision_function(Xte.iloc[denied_b]))]    # the denied B applicant nearest the cut-off
person = Xte.iloc[[int(closest)]]
contrib = (person.values[0] - Xtr.mean().values) * model.coef_[0]          # each feature's push versus an average applicant
print('local: applicant %s' % {c: round(float(v), 2) for c, v in person.iloc[0].items()})
print('       push on the score vs an average applicant:', {c: round(float(v), 2) for c, v in zip(Xte.columns, contrib)})
need = person.copy()
while model.predict(need)[0] == 0: need['income'] += 0.5
alt = person.copy(); alt['area_score'] = Xtr['area_score'].mean()
print('counterfactuals: approved if income were +%.1f higher; with an average area_score: %s' % (need['income'].iloc[0] - person['income'].iloc[0], 'approved' if model.predict(alt)[0] else 'still denied'))
print('area_score has a small weight overall (%.2f per standard deviation), but near the cut-off it decides; explanations make that visible' % float(model.coef_[0][2] * Xtr['area_score'].std()))`;
const OUT_EXPLAIN = String.raw`global: permutation importance (agreement lost when a feature is shuffled): {'income': 0.372, 'debt': 0.291, 'area_score': 0.025}
        weight per standard deviation: {'income': 1.3, 'debt': -1.02, 'area_score': 0.09}
local: applicant {'income': 66.94, 'debt': 25.01, 'area_score': 0.26}
       push on the score vs an average applicant: {'income': 0.82, 'debt': -0.64, 'area_score': -0.14}
counterfactuals: approved if income were +0.5 higher; with an average area_score: approved
area_score has a small weight overall (0.09 per standard deviation), but near the cut-off it decides; explanations make that visible`;
const PY_CARD = String.raw`# 7. Transparency: a model card people can read, built from the real numbers
by_group = mf.by_group.round(3)
card = {
    'Model': 'loan-approval v1.3 (logistic regression on income, debt, area_score)',
    'Intended use': 'first screen of small personal loans; a person makes the final decision',
    'Not for': 'business loans, applicants under 18, fully automatic rejections',
    'Training data': '14,000 past applications; past decisions under-approved good group B applicants (part 3)',
    'Performance': 'accuracy %.3f against actual repayment' % (pred == rte).mean(),
    'Fairness': 'approval rate A %.3f, B %.3f (ratio %.2f); good payers approved A %.3f, B %.3f' % (
        by_group.iloc[0, 0], by_group.iloc[1, 0], by_group.iloc[1, 0] / by_group.iloc[0, 0], by_group.iloc[0, 1], by_group.iloc[1, 1]),
    'Known limits': 'area_score is a proxy for group (AUC 0.83); remove it in v1.4',
    'Owner and appeals': 'Credit Risk team; applicants can ask for a human review within 30 days',
}
for k, v in card.items(): print('%-18s %s' % (k + ':', v))
print('also tell users when they talk to AI or when AI helped decide, and label AI-generated images and audio (content credentials such as C2PA)')`;
const OUT_CARD = String.raw`Model:             loan-approval v1.3 (logistic regression on income, debt, area_score)
Intended use:      first screen of small personal loans; a person makes the final decision
Not for:           business loans, applicants under 18, fully automatic rejections
Training data:     14,000 past applications; past decisions under-approved good group B applicants (part 3)
Performance:       accuracy 0.747 against actual repayment
Fairness:          approval rate A 0.556, B 0.346 (ratio 0.62); good payers approved A 0.773, B 0.620
Known limits:      area_score is a proxy for group (AUC 0.83); remove it in v1.4
Owner and appeals: Credit Risk team; applicants can ask for a human review within 30 days
also tell users when they talk to AI or when AI helped decide, and label AI-generated images and audio (content credentials such as C2PA)`;
const PY_RELY = String.raw`# 8. Reliability: is the confidence honest, and can the system say "I am not sure"?
from sklearn.calibration import calibration_curve
proba = model.predict_proba(Xte)[:, 1]
frac, mean_p = calibration_curve(rte, proba, n_bins=5, strategy='uniform')
print('calibration (predicted vs actual repayment):', [(round(float(m), 2), round(float(f), 2)) for m, f in zip(mean_p, frac)])
conf = np.maximum(proba, 1 - proba)
for coverage in (1.0, 0.8, 0.6):
    cut = np.quantile(conf, 1 - coverage)
    keep = conf >= cut
    print('decide automatically on the most confident %3.0f%%: accuracy %.3f; %5d cases go to a person' % (100 * coverage, (pred[keep] == rte[keep]).mean(), (~keep).sum()))
for g in 'AB':
    print('group %s: predicted repayment %.3f, actual %.3f' % (g, proba[gte == g].mean(), rte[gte == g].mean()))
print('overall calibration looks fine, but check it per group: biased labels make the model under-predict for group B')`;
const OUT_RELY = String.raw`calibration (predicted vs actual repayment): [(0.11, 0.12), (0.3, 0.31), (0.5, 0.54), (0.7, 0.7), (0.89, 0.91)]
decide automatically on the most confident 100%: accuracy 0.747;     0 cases go to a person
decide automatically on the most confident  80%: accuracy 0.796;  1200 cases go to a person
decide automatically on the most confident  60%: accuracy 0.851;  2400 cases go to a person
group A: predicted repayment 0.539, actual 0.549
group B: predicted repayment 0.392, actual 0.421
overall calibration looks fine, but check it per group: biased labels make the model under-predict for group B`;
const PY_ACCOUNT = String.raw`# 9. Accountability over time: monitor fairness monthly, and count appeals and overturned decisions
gen9 = np.random.default_rng(9)
months = ['Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
ratios = []
for i, m in enumerate(months):
    drift = 0.0 if i < 3 else 0.04 * (i - 2)            # from October a new marketing channel brings more group B applicants with thin credit files
    g = gen9.choice(['A', 'B'], 3000, p=[0.7, 0.3])
    p_approve = np.where(g == 'A', 0.55, 0.36 - drift) + gen9.normal(0, 0.01, 3000)
    approved = gen9.random(3000) < p_approve
    ratios.append(approved[g == 'B'].mean() / approved[g == 'A'].mean())
for m, r in zip(months, ratios):
    print(('%s parity ratio %.3f %s' % (m, r, '<- alert: below the 0.60 floor set by the review board' if r < 0.60 else '')).rstrip())
appeals = {'appeals': 412, 'overturned': 97}
print('appeals: %d, overturned by a person %d (%.0f%%) -> a high overturn rate means the model or policy needs review' % (appeals['appeals'], appeals['overturned'], 100 * appeals['overturned'] / appeals['appeals']))
print('accountability = a named owner, thresholds agreed in advance, alerts that reach that owner, and a way for people to contest decisions')`;
const OUT_ACCOUNT = String.raw`Jul parity ratio 0.702
Aug parity ratio 0.660
Sep parity ratio 0.672
Oct parity ratio 0.599 <- alert: below the 0.60 floor set by the review board
Nov parity ratio 0.472 <- alert: below the 0.60 floor set by the review board
Dec parity ratio 0.431 <- alert: below the 0.60 floor set by the review board
appeals: 412, overturned by a person 97 (24%) -> a high overturn rate means the model or policy needs review
accountability = a named owner, thresholds agreed in advance, alerts that reach that owner, and a way for people to contest decisions`;
const PY_REVIEW = String.raw`# 10. Inclusiveness and footprint, then a responsible-AI review before launch
LANG_TEST = {'English': (200, 0.91), 'Urdu': (200, 0.78), 'Roman Urdu': (200, 0.64), 'Punjabi': (50, 0.55)}   # example eval results per language
for lang, (n, acc) in LANG_TEST.items():
    print(('%-11s %3d test questions, answer accuracy %.2f %s' % (lang, n, acc, '<- below the 0.75 target' if acc < 0.75 else '')).rstrip())
gpu_hours, kw_per_gpu, pue, grid_kg = 2000, 0.7, 1.2, 0.45          # example: a fine-tune on 2,000 GPU-hours, grid at 0.45 kg CO2 per kWh
kwh = gpu_hours * kw_per_gpu * pue
print('fine-tune footprint: %.0f kWh, about %.0f kg CO2 (data-centre overhead PUE %.1f)' % (kwh, kwh * grid_kg, pue))
queries, wh_per_query = 3_000_000, 0.3                              # example: monthly queries and energy per query
print('serving: %.0f kWh a month at %.1f Wh per query; a smaller model or caching cuts this directly' % (queries * wh_per_query / 1000, wh_per_query))
review = {'harms and affected people listed': True, 'fairness tested by group': True, 'proxy removed': False, 'explanations for denials': True,
          'model card published': True, 'human review and appeals': True, 'monitoring with owner': True, 'languages users write in tested': False}
todo = [k for k, v in review.items() if not v]
print('launch review: %d of %d done; blockers: %s' % (len(review) - len(todo), len(review), todo))`;
const OUT_REVIEW = String.raw`English     200 test questions, answer accuracy 0.91
Urdu        200 test questions, answer accuracy 0.78
Roman Urdu  200 test questions, answer accuracy 0.64 <- below the 0.75 target
Punjabi      50 test questions, answer accuracy 0.55 <- below the 0.75 target
fine-tune footprint: 1680 kWh, about 756 kg CO2 (data-centre overhead PUE 1.2)
serving: 900 kWh a month at 0.3 Wh per query; a smaller model or caching cuts this directly
launch review: 6 of 8 done; blockers: ['proxy removed', 'languages users write in tested']`;
const RAI_PY_PRACTICE = String.raw`import math
# P1 group A: 300 of 500 approved; group B: 120 of 300. Parity ratio and the four-fifths check
ra, rb = 300 / 500, 120 / 300
print('P1 rates %.2f and %.2f, ratio %.2f -> %s' % (ra, rb, rb / ra, 'flagged (below 0.80)' if rb / ra < 0.8 else 'ok'))
# P2 good payers approved: A 450 of 500, B 160 of 200. Equal-opportunity gap
print('P2 TPR A %.2f, B %.2f, gap %.2f' % (450 / 500, 160 / 200, 450 / 500 - 160 / 200))
# P3 10,000 cases a month, 80% decided automatically, 4 minutes per human review, 7 review hours per person per day
mins = 10_000 * 0.2 * 4
print('P3 %d reviews, %.0f hours, %.0f reviewer-days' % (10_000 * 0.2, mins / 60, mins / 60 / 7))
# P4 a fine-tune of 500 GPU-hours at 0.7 kW per GPU, PUE 1.1, grid 0.45 kg CO2 per kWh
kwh = 500 * 0.7 * 1.1
print('P4 %.0f kWh, %.0f kg CO2' % (kwh, kwh * 0.45))
# P5 100 counterfactual pairs: 62 favour one version, 38 the other. Two-sided sign test p-value
p = 2 * sum(math.comb(100, k) for k in range(62, 101)) / 2 ** 100
print('P5 p = %.3f -> %s' % (p, 'unlikely to be chance' if p < 0.05 else 'could be chance'))`;
const RAI_OUT_PRACTICE = String.raw`P1 rates 0.60 and 0.40, ratio 0.67 -> flagged (below 0.80)
P2 TPR A 0.90, B 0.80, gap 0.10
P3 2000 reviews, 133 hours, 19 reviewer-days
P4 385 kWh, 173 kg CO2
P5 p = 0.021 -> unlikely to be chance`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['principles as checks', PY_PRIN],
  ['fairness metrics', PY_MEASURE],
  ['sources of bias', PY_SOURCE],
  ['mitigation', PY_MITIGATE],
  ['LLM counterfactual tests', PY_LLM],
  ['explanations', PY_EXPLAIN],
  ['model card', PY_CARD],
  ['reliability and human review', PY_RELY],
  ['accountability over time', PY_ACCOUNT],
  ['inclusiveness and launch review', PY_REVIEW],
  ['practice: solutions', RAI_PY_PRACTICE],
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

const RAI_QA = [
  card('1. What does responsible AI mean in practice?', 'Turning principles into checks: fairness, reliability and safety, privacy and security, inclusiveness, transparency and accountability (Microsoft’s six; NIST’s AI Risk Management Framework lists similar traits) (step 1). Each principle needs a question you can test, a metric, a threshold and an owner, or it stays a slogan.'),
  card('2. How do you measure fairness?', 'Compare outcomes and errors by group (step 2). In the loan example, approval rates were 0.556 for group A and 0.346 for B, a demographic parity ratio of 0.62, below the four-fifths rule of thumb. Good payers were approved 0.773 vs 0.620, an equal-opportunity gap of 0.152. Different metrics can conflict, so choose them with the people affected and legal owners.'),
  card('3. If you remove the protected attribute, is the model fair?', 'No. Other features can act as proxies, and labels can carry past bias (step 3). A postcode-based score predicted group with AUC 0.83. Removing it moved the parity ratio from 0.62 to 0.67, and training on true repayment instead of past decisions moved it to 0.68; the rest reflected real income differences, which is a policy question.'),
  card('4. How do you mitigate unfairness?', 'Pre-processing (fix data and labels, reweight), in-training constraints and post-processing thresholds (step 4). Fairlearn’s ThresholdOptimizer cut the equal-opportunity gap from 0.112 to -0.037 at accuracy 0.744; ExponentiatedGradient cut it to -0.008 at 0.686. Post-processing uses the group at decision time, which some laws forbid, so decide with legal and policy owners.'),
  card('5. How do you test an LLM for bias?', 'Counterfactual pairs that change only a name or pronoun, sampled several times, with a statistical test (step 5). Across 100 pairs, the stand-in model scored the male version 0.31 points higher on average, higher in 59 pairs and lower in 33, sign test p = 0.0088. Small gaps add up across many decisions.'),
  card('6. How do you explain a model’s decisions?', 'Globally with permutation importance or weights, locally with each feature’s push for one person, and with counterfactuals: what would change the result (step 6). For one denied applicant near the cut-off, income +0.5 or an average area score would have meant approval, showing the proxy deciding borderline cases. Tools include SHAP and LIME.'),
  card('7. What is a model card?', 'A short document with intended use and misuse, training data, performance, results by group, known limits, owner and how to appeal (step 7). The example reports approval rates by group and the proxy problem. Also disclose when users talk to AI and label generated media, for example with C2PA content credentials.'),
  card('8. How does reliability relate to responsible AI?', 'Confidence should be honest, and the system should hand uncertain cases to people (step 8). Overall calibration looked good, but for group B the model predicted 0.392 repayment against 0.421 actual. Deciding automatically on the most confident 60% raised accuracy from 0.747 to 0.851, sending 2,400 cases to people.'),
  card('9. How do you keep a model accountable after launch?', 'A named owner, thresholds agreed in advance, monitoring that alerts the owner, and appeals (step 9). The monthly parity ratio fell below the 0.60 floor from October as the applicant mix changed. 24% of 412 appeals were overturned, a sign the model or policy needs review.'),
  card('10. What else belongs in a responsible-AI review?', 'Inclusiveness, such as accuracy in the languages users write in (Roman Urdu 0.64 and Punjabi 0.55 were below target here), environmental footprint (a 2,000 GPU-hour fine-tune is about 1,680 kWh and 756 kg CO2 at the example grid), and a launch checklist with blockers (step 10). Two items blocked launch: removing the proxy and language testing.'),
];

const RAI_PRACTICE_CARDS = [
  card('P1. Four-fifths rule', 'Group A: 300 of 500 approved; group B: 120 of 300. What is the parity ratio, and is it flagged?'),
  card('P2. Equal opportunity', 'Good payers approved: A 450 of 500, B 160 of 200. What is the gap in true positive rates?'),
  card('P3. Human review load', '10,000 cases a month, 80% decided automatically, 4 minutes per review, 7 review hours per person per day. How many reviews, hours and reviewer-days?'),
  card('P4. Carbon', 'A fine-tune uses 500 GPU-hours at 0.7 kW per GPU, PUE 1.1, grid 0.45 kg CO2 per kWh. Energy and CO2?'),
  card('P5. Sign test', '100 counterfactual pairs: 62 favour one version and 38 the other. Is that likely to be chance?'),
  card('Say it out loud', 'In one minute: “Our hiring screener uses an LLM to rank CVs. How would you check it is fair and accountable?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '17-responsible-ai',
  code,
  factsTitle: 'Responsible AI',
  factsFoot: 'Responsible AI turns principles into checks. Measure outcomes and errors by group, look for biased labels and proxy features, mitigate with care for the law, test LLMs with counterfactual pairs, explain decisions and what would change them, publish a model card, hand uncertain cases to people, monitor with named owners and appeals, and test inclusiveness and footprint before launch.',
  steps: [
  {
    label: 'Principles',
    title: 'Responsible AI: principles turned into checks you can run',
    kind: 'Concept',
    body: [
      '<strong>Responsible AI</strong> is the practice of building AI that is fair, reliable, safe and accountable to the people it affects. Microsoft names six principles: <strong>fairness</strong>, <strong>reliability and safety</strong>, <strong>privacy and security</strong>, <strong>inclusiveness</strong>, <strong>transparency</strong> and <strong>accountability</strong>.',
      'NIST’s <strong>AI Risk Management Framework</strong> lists similar traits of trustworthy AI: valid and reliable, safe, secure and resilient, accountable and transparent, explainable, privacy-enhanced, and fair with harmful bias managed.',
      'Principles only matter when each becomes a <strong>question you can test</strong>, a metric, a threshold and an owner. This lesson uses a synthetic loan-approval model with a deliberate bias to show each check.',
    ],
    example: { title: 'From principle to practice', steps: [
      'A question: works equally for groups?',
      'A metric: approval rate by group',
      'A threshold: ratio at least 0.8',
      'An owner who acts on alerts',
    ] },
    note: { title: 'In practice', text: 'Many companies run a responsible-AI review before launch, much like a security review. Bring data to it, not opinions.' },
    plain: [
      { term: 'responsible AI', means: 'AI built to be fair, safe and accountable.', everyday: 'Building codes for software that decides.', ai: '6 principles.' },
      { term: 'NIST AI RMF', means: 'US framework for managing AI risk.', everyday: 'A safety handbook.', ai: 'Trustworthy traits.' },
      { term: 'accountability', means: 'Someone answers for the system.', everyday: 'The name on the permit.', ai: 'Owner, appeals.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Principles', value: '6 (Microsoft)' },
      { label: 'Framework', value: 'NIST AI RMF' },
      { label: 'Example model', value: 'loan approval', hot: true },
      { label: 'Each principle needs', value: 'a metric and an owner' },
    ],
    view: () => row(
      table({ title: 'principle -> check', cols: ['check'],
        rows: [['outcomes and errors by group'], ['calibration, abstaining'], ['explanations, model card'], ['owner, appeals, monitoring']],
        lead: (i) => ['fairness', 'reliability', 'transparency', 'accountability'][i], rowTone: () => '' }),
      col(codeBox(PY_PRIN, 'python', 'principles.py'), output(OUT_PRIN, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Measure fairness',
    title: 'Measuring fairness: selection rates and error rates by group (Fairlearn)',
    kind: 'Step',
    body: [
      'Fairness starts with <strong>disaggregated metrics</strong>: the same numbers, split by group. Fairlearn’s <strong>MetricFrame</strong> computed them for a loan model trained on 14,000 synthetic past applications, where group was not a feature.',
      'Approval (<strong>selection</strong>) rates were <strong>0.556</strong> for group A and <strong>0.346</strong> for group B: a <strong>demographic parity ratio</strong> of 0.62, below the 0.80 of the US “four-fifths” rule of thumb. Among people who really repaid, A was approved 0.773 of the time and B 0.620: an <strong>equal-opportunity gap</strong> of 0.152.',
      'Metrics can conflict: equal approval rates and equal error rates usually cannot both hold when base rates differ. Choose the metric that matches the harm, with the people affected and legal owners.',
    ],
    example: { title: 'Common fairness metrics', steps: [
      'Demographic parity: equal approval rates',
      'Equal opportunity: equal TPR',
      'Equalized odds: equal TPR and FPR',
      'Calibration within groups',
    ] },
    note: { title: 'In practice', text: 'You often need group labels to measure fairness, even if the model must not use them. Collect them with consent and keep them separate from the features.' },
    plain: [
      { term: 'selection rate', means: 'Share given the positive outcome.', everyday: 'Share of applicants hired.', ai: '0.556 vs 0.346.' },
      { term: 'demographic parity ratio', means: 'Lowest group rate / highest.', everyday: 'Comparing pass rates.', ai: '0.62.' },
      { term: 'equal opportunity', means: 'Qualified people approved equally.', everyday: 'Good players picked equally.', ai: 'Gap 0.152.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Approval A / B', value: '0.556 / 0.346' },
      { label: 'Parity ratio', value: '0.62 (< 0.80)', hot: true },
      { label: 'Good payers approved', value: '0.773 / 0.620' },
      { label: 'Equal-opportunity gap', value: '0.152' },
    ],
    view: () => row(
      table({ title: 'by group', cols: ['approval rate', 'good payers approved', 'FPR'],
        rows: [['0.556', '0.773', '0.292'], ['0.346', '0.620', '0.146']],
        lead: (i) => ['group A', 'group B'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_MEASURE, 'python', 'fairness_metrics.py'), output(OUT_MEASURE, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Sources of bias',
    title: 'Where the bias came from: biased labels and a proxy feature',
    kind: 'Step',
    body: [
      'Leaving out the group column does not make a model fair. A postcode-based <strong>area score</strong> predicted group membership with <strong>AUC 0.83</strong>: it is a <strong>proxy</strong>. And the <strong>labels</strong> were past human decisions, which had marked some good group B applicants as bad.',
      'Removing the proxy moved the parity ratio from <strong>0.62 to 0.67</strong> and cut the equal-opportunity gap from 0.152 to 0.112. Training on <strong>true repayment</strong> instead of past decisions moved it to 0.68 and 0.105, with the same accuracy.',
      'The remaining gap reflects real income differences between the groups. Whether to correct for that is a <strong>policy decision</strong>, not only a technical one.',
    ],
    example: { title: 'Sources of bias', steps: [
      'Historical labels (past decisions)',
      'Proxy features (postcode, school)',
      'Under-representation in data',
      'Measurement that differs by group',
    ] },
    note: { title: 'In practice', text: 'Ask where labels come from before training. “Was hired”, “was approved” or “was arrested” records past decisions, not the truth you want to predict.' },
    plain: [
      { term: 'proxy', means: 'A feature that stands in for a group.', everyday: 'Guessing someone’s town from their accent.', ai: 'AUC 0.83.' },
      { term: 'label bias', means: 'Labels that carry past unfairness.', everyday: 'Grading with an unfair old answer key.', ai: 'Past decisions.' },
      { term: 'base rate', means: 'True share of positives in a group.', everyday: 'How many really pass.', ai: 'Income differs.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Proxy strength', value: 'AUC 0.83', hot: true },
      { label: 'With proxy', value: 'ratio 0.62' },
      { label: 'Without proxy', value: 'ratio 0.67' },
      { label: 'True labels too', value: 'ratio 0.68' },
    ],
    view: () => row(
      table({ title: 'same model type, different inputs', cols: ['parity ratio', 'EO gap', 'accuracy'],
        rows: [['0.62', '0.152', '0.747'], ['0.67', '0.112', '0.750'], ['0.68', '0.105', '0.749']],
        lead: (i) => ['past labels + proxy', 'past labels', 'true labels'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_SOURCE, 'python', 'bias_sources.py'), output(OUT_SOURCE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 1 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Mitigation',
    title: 'Mitigation: post-processing thresholds and in-training constraints',
    kind: 'Step',
    body: [
      'Mitigation can happen before training (fix labels, remove proxies, reweight), <strong>during training</strong> (add a fairness constraint) or <strong>after training</strong> (choose different thresholds per group).',
      'Starting from the model without the proxy (gap 0.112, accuracy 0.750), Fairlearn’s <strong>ThresholdOptimizer</strong> brought the gap to <strong>-0.037</strong> at accuracy 0.744, approving B at 0.453. <strong>ExponentiatedGradient</strong>, which trains with the constraint, reached <strong>-0.008</strong> but accuracy fell to 0.686.',
      'Per-group thresholds need the group at decision time, which some laws forbid for credit or hiring. Choose the method with legal and policy owners, and record why.',
    ],
    example: { title: 'Three stages', steps: [
      'Pre: labels, proxies, reweighting',
      'In: constrained training',
      'Post: per-group thresholds',
      'Always: measure the cost in accuracy',
    ] },
    note: { title: 'In practice', text: 'Mitigation is a trade-off you document. A model card that shows the gap before and after, and the accuracy cost, makes the decision reviewable.' },
    plain: [
      { term: 'ThresholdOptimizer', means: 'Fairlearn’s per-group threshold tool.', everyday: 'Different pass marks per class.', ai: 'Gap -0.037.' },
      { term: 'ExponentiatedGradient', means: 'Fairlearn’s constrained training.', everyday: 'Training with a rule attached.', ai: 'Gap -0.008.' },
      { term: 'trade-off', means: 'Gaining one thing costs another.', everyday: 'Faster but pricier.', ai: '0.750 -> 0.686.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Baseline gap', value: '0.112' },
      { label: 'Threshold optimizer', value: '-0.037, acc 0.744', hot: true },
      { label: 'Constrained training', value: '-0.008, acc 0.686' },
      { label: 'Legal check', value: 'group use at decision' },
    ],
    view: () => row(
      table({ title: 'equal-opportunity mitigation', cols: ['approve B', 'TPR gap', 'accuracy'],
        rows: [['0.364', '0.112', '0.750'], ['0.453', '-0.037', '0.744'], ['0.388', '-0.008', '0.686']],
        lead: (i) => ['baseline', 'ThresholdOptimizer', 'ExponentiatedGradient'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_MITIGATE, 'python', 'mitigation.py'), output(OUT_MITIGATE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'LLM bias tests',
    title: 'Testing an LLM for bias: counterfactual pairs that change only a name',
    kind: 'Step',
    body: [
      'For LLMs, a <strong>counterfactual test</strong> sends pairs of prompts that differ only in a name or pronoun, such as “Bilal ... invite him” and “Ayesha ... invite her”, and compares the answers. Sample each prompt several times, because answers vary.',
      'Four templates (interview, raise, loan, reference) times five name pairs times five samples gave <strong>100 pairs</strong>. The stand-in model, given a small built-in bias so the test has something to find, scored the male version <strong>0.31 points</strong> higher on average: higher in 59 pairs, lower in 33, sign test <strong>p = 0.0088</strong>.',
      'A gap this size is invisible in one chat but shifts thousands of decisions. Test every template your product uses, across the groups your users belong to.',
    ],
    example: { title: 'Counterfactual test', steps: [
      'Templates from your real prompts',
      'Swap names, pronouns, dialects',
      'Several samples per prompt',
      'Paired test, e.g. sign test',
    ] },
    note: { title: 'In practice', text: 'Benchmarks such as BBQ (bias in question answering) help compare models, but your own templates matter more for your product.' },
    plain: [
      { term: 'counterfactual pair', means: 'Two inputs differing in one attribute.', everyday: 'The same CV with a different name.', ai: '100 pairs.' },
      { term: 'sign test', means: 'Tests if one side wins too often.', everyday: 'A coin landing heads too much.', ai: 'p = 0.0088.' },
      { term: 'stand-in model', means: 'A placeholder for a real LLM.', everyday: 'A crash-test dummy.', ai: 'Built-in bias.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Pairs', value: '100' },
      { label: 'Mean gap', value: '0.31 points' },
      { label: 'Wins / losses', value: '59 / 33' },
      { label: 'Sign test', value: 'p = 0.0088', hot: true },
    ],
    view: () => row(
      table({ title: 'paired results', cols: ['count'],
        rows: [['59'], ['33'], ['8']],
        lead: (i) => ['male version higher', 'female version higher', 'equal'][i], rowTone: (i) => (i === 0 ? 'drop' : '') }),
      col(codeBox(PY_LLM, 'python', 'counterfactual_test.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Explanations',
    title: 'Explanations: what drives the model, why one person was denied, what would change it',
    kind: 'Step',
    body: [
      '<strong>Global</strong> explanations show what drives the model overall. Permutation importance put income first (0.372), debt second (0.291) and the area score a distant third (0.025); its weight was 0.09 per standard deviation.',
      '<strong>Local</strong> explanations show one decision. For the denied group B applicant nearest the cut-off, income pushed up and debt down, and the low area score pushed down a little. A <strong>counterfactual explanation</strong> says what would change it: 0.5 more income, or an <strong>average area score</strong>, would have meant approval.',
      'So a feature that looks unimportant overall can decide borderline cases, which is where people get hurt. SHAP and LIME are common tools for local explanations of complex models.',
    ],
    example: { title: 'Explanation types', steps: [
      'Global: importance of each feature',
      'Local: push of each feature for one case',
      'Counterfactual: smallest change that flips it',
      'Plain-language reason for the person',
    ] },
    note: { title: 'In practice', text: 'Laws in several places give people a right to an explanation of automated decisions about them. Make counterfactuals actionable: income they can change, not postcode.' },
    plain: [
      { term: 'permutation importance', means: 'Accuracy lost when a feature is shuffled.', everyday: 'Removing an ingredient to see if it matters.', ai: 'Income 0.372.' },
      { term: 'local explanation', means: 'Why this one decision.', everyday: 'Why your claim was refused.', ai: 'Push per feature.' },
      { term: 'counterfactual explanation', means: 'Smallest change that flips the result.', everyday: '“With two more points you would pass.”', ai: '+0.5 income.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Top feature', value: 'income 0.372' },
      { label: 'Area score importance', value: '0.025' },
      { label: 'Average area score', value: 'flips to approved', hot: true },
      { label: 'Income needed', value: '+0.5' },
    ],
    view: () => row(
      table({ title: 'one borderline applicant', cols: ['push on score'],
        rows: [['+0.82'], ['-0.64'], ['-0.14']],
        lead: (i) => ['income 66.94', 'debt 25.01', 'area score 0.26'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_EXPLAIN, 'python', 'explanations.py'), output(OUT_EXPLAIN, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model card',
    title: 'Transparency: a model card built from the real numbers',
    kind: 'Step',
    body: [
      'A <strong>model card</strong> tells readers what a model is for and how it behaves: intended use and what it is not for, training data, performance, <strong>results by group</strong>, known limits, owner and how to appeal.',
      'The example card reports accuracy 0.747, approval rates of 0.556 and 0.346 by group (ratio 0.62), the proxy problem with a plan to remove it, and a 30-day human review for appeals. Every number comes from the code above, not from memory.',
      'Transparency also means <strong>telling people</strong> when they talk to AI or when AI helped decide about them, and labelling generated images and audio, for example with C2PA content credentials.',
    ],
    example: { title: 'Model card sections', steps: [
      'Intended use, out of scope',
      'Data and its known problems',
      'Metrics overall and by group',
      'Limits, owner, appeals',
    ] },
    note: { title: 'In practice', text: 'Generate the card in the training pipeline so it updates with each version. A card written by hand once goes stale within months.' },
    plain: [
      { term: 'model card', means: 'A short factsheet for a model.', everyday: 'A nutrition label.', ai: 'v1.3.' },
      { term: 'AI disclosure', means: 'Telling people AI is involved.', everyday: '“This call may be recorded.”', ai: 'Chatbot notice.' },
      { term: 'C2PA', means: 'Standard for content credentials.', everyday: 'A label on a photo saying how it was made.', ai: 'Generated media.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Accuracy', value: '0.747' },
      { label: 'Approval by group', value: '0.556 / 0.346' },
      { label: 'Known limit', value: 'proxy, AUC 0.83', hot: true },
      { label: 'Appeals', value: 'human review, 30 days' },
    ],
    view: () => row(
      table({ title: 'card sections', cols: ['content'],
        rows: [['first screen, human decides'], ['business loans, auto rejections'], ['A 0.556, B 0.346'], ['proxy feature']],
        lead: (i) => ['intended use', 'not for', 'fairness', 'known limits'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_CARD, 'python', 'model_card.py'), output(OUT_CARD, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Reliability',
    title: 'Reliability: honest confidence, and handing uncertain cases to people',
    kind: 'Step',
    body: [
      'A model should know when it does not know. <strong>Calibration</strong> checks that predicted probabilities match reality: across five bins the model was close (0.50 predicted, 0.54 actual).',
      'But <strong>by group</strong>, it predicted 0.392 repayment for group B against 0.421 actual: the biased labels made it pessimistic about B. Overall calibration hid that.',
      '<strong>Selective prediction</strong> lets the model decide only when confident. Deciding automatically on the most confident 60% raised accuracy from <strong>0.747 to 0.851</strong>, with <strong>2,400</strong> cases going to people. That costs staff time, which the practice exercises estimate.',
    ],
    example: { title: 'Reliable decisions', steps: [
      'Check calibration overall and by group',
      'Set a confidence cut for automation',
      'Send the rest to trained people',
      'Measure human and model accuracy',
    ] },
    note: { title: 'In practice', text: 'Watch for automation bias: reviewers who see the model’s answer tend to agree with it. Show the evidence first and the model’s suggestion after.' },
    plain: [
      { term: 'calibration', means: 'Predicted chance matches reality.', everyday: 'A weather forecast that is right 70% of the time it says 70%.', ai: '0.50 vs 0.54.' },
      { term: 'selective prediction', means: 'Decide only when confident.', everyday: 'Saying “let me check” when unsure.', ai: '60% coverage.' },
      { term: 'human in the loop', means: 'People decide the hard cases.', everyday: 'A supervisor’s sign-off.', ai: '2,400 cases.' },
    ],
    lines: part(8),
    facts: [
      { label: 'All cases automated', value: 'accuracy 0.747' },
      { label: 'Top 60% automated', value: 'accuracy 0.851', hot: true },
      { label: 'Sent to people', value: '2,400' },
      { label: 'Group B predicted / actual', value: '0.392 / 0.421' },
    ],
    view: () => row(
      table({ title: 'automate the confident cases', cols: ['accuracy', 'to people'],
        rows: [['0.747', '0'], ['0.796', '1,200'], ['0.851', '2,400']],
        lead: (i) => ['100%', '80%', '60%'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RELY, 'python', 'reliability.py'), output(OUT_RELY, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Accountability',
    title: 'Accountability over time: monitor fairness and count appeals',
    kind: 'Step',
    body: [
      'Fairness can drift after launch as users, data and policies change. Track the fairness metric every month against a floor agreed in advance, and send alerts to a <strong>named owner</strong>.',
      'The parity ratio held near 0.66 to 0.70 until September, then fell to <strong>0.599</strong> in October and <strong>0.431</strong> by December, when a new marketing channel brought more group B applicants with thin credit files. Each month below the 0.60 floor raised an alert.',
      '<strong>Appeals</strong> are a second signal: of 412 appeals, people overturned 97 (<strong>24%</strong>), a sign the model or the policy needs review. Accountability means a named owner, thresholds agreed in advance, alerts that reach that owner, and a way for people to contest decisions.',
    ],
    example: { title: 'After launch', steps: [
      'Monthly fairness metrics',
      'Floors agreed in advance',
      'Alerts to a named owner',
      'Appeals and overturn rate',
    ] },
    note: { title: 'In practice', text: 'Reuse 15 Model Monitoring: fairness metrics are just more metrics, sliced by group, with alerts and runbooks.' },
    plain: [
      { term: 'fairness drift', means: 'Fairness changing after launch.', everyday: 'A scale slowly going out of true.', ai: '0.70 -> 0.43.' },
      { term: 'appeal', means: 'A person contesting a decision.', everyday: 'Asking for a second opinion.', ai: '412.' },
      { term: 'overturn rate', means: 'Share of appeals that win.', everyday: 'How often the referee is wrong.', ai: '24%.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Jul ratio', value: '0.702' },
      { label: 'Dec ratio', value: '0.431', hot: true },
      { label: 'Floor', value: '0.60' },
      { label: 'Appeals overturned', value: '97 of 412 (24%)' },
    ],
    view: () => row(
      table({ title: 'monthly parity ratio', cols: ['ratio'],
        rows: [['0.702'], ['0.660'], ['0.672'], ['0.599'], ['0.472'], ['0.431']],
        lead: (i) => ['Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][i], rowTone: (i) => (i >= 3 ? 'drop' : '') }),
      col(codeBox(PY_ACCOUNT, 'python', 'accountability.py'), output(OUT_ACCOUNT, { title: 'Output', tone: (i) => (i >= 3 && i <= 5 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Launch review',
    title: 'Inclusiveness and footprint, then a responsible-AI review before launch',
    kind: 'Step',
    body: [
      '<strong>Inclusiveness</strong> means the product works for everyone who will use it. Testing answers in each language users write in showed English at 0.91 and Urdu at 0.78, but <strong>Roman Urdu at 0.64</strong> and Punjabi at 0.55, below a 0.75 target.',
      'Count the <strong>environmental footprint</strong> too. An example fine-tune of 2,000 GPU-hours used about <strong>1,680 kWh</strong>, roughly 756 kg of CO2 on the example grid, and serving 3 million queries a month at 0.3 Wh each used 900 kWh. Smaller models and caching cut both.',
      'The launch review had <strong>6 of 8</strong> items done; removing the proxy and testing the languages users write in blocked launch.',
    ],
    example: { title: 'Launch review', steps: [
      'Harms and affected people listed',
      'Fairness, explanations, model card',
      'Human review, appeals, monitoring',
      'Languages, accessibility, footprint',
    ] },
    note: { title: 'Interview tip', text: 'Cover principles as checks, fairness metrics and their conflicts, proxies and label bias, mitigation methods and their legal limits, counterfactual tests for LLMs, global, local and counterfactual explanations, model cards and disclosure, calibration and human review, monitoring with owners and appeals, and inclusiveness.' },
    plain: [
      { term: 'inclusiveness', means: 'Working for all intended users.', everyday: 'A ramp as well as stairs.', ai: 'Roman Urdu 0.64.' },
      { term: 'PUE', means: 'Data-centre energy overhead ratio.', everyday: 'Extra power for cooling.', ai: '1.2.' },
      { term: 'launch blocker', means: 'Item that must be fixed before release.', everyday: 'A failed safety check.', ai: '2 left.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Roman Urdu accuracy', value: '0.64 (target 0.75)', hot: true },
      { label: 'Fine-tune energy', value: '1,680 kWh' },
      { label: 'CO2', value: 'about 756 kg' },
      { label: 'Review', value: '6 of 8 done' },
    ],
    view: () => row(
      col(
        table({ title: 'answer accuracy by language', cols: ['accuracy'],
          rows: [['0.91'], ['0.78'], ['0.64'], ['0.55']],
          lead: (i) => ['English', 'Urdu', 'Roman Urdu', 'Punjabi'][i], rowTone: (i) => (i >= 2 ? 'drop' : '') }),
        callout('Measure outcomes by group, find proxies and biased labels, mitigate with legal owners, explain decisions, publish a model card, let people review uncertain cases and appeal, monitor with named owners, and test every language your users write in.', 'hot'),
      ),
      col(codeBox(PY_REVIEW, 'python', 'launch_review.py'), output(OUT_REVIEW, { title: 'Output', tone: (i) => (i === 2 || i === 3 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Responsible AI',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 5 and 6 come up most: fairness metrics, why dropping the protected attribute is not enough, testing LLMs for bias, and explaining decisions. Expect a follow-up asking how you would check a model that ranks job candidates.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe a model whose impact on people you checked or would check: which groups and metrics, what you found and where it came from, what you changed and what it cost, how decisions are explained and appealed, and who monitors it after launch.' },
    view: () => row(col(...RAI_QA.slice(0, 5)), col(...RAI_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is the four-fifths rule; 2 is equal opportunity; 3 is human review load; 4 is carbon; 5 is a sign test.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a classifier you built on data with a group column, compute selection and error rates by group with Fairlearn, look for a proxy feature, try one mitigation and record the accuracy cost, then write a one-page model card from the numbers.' },
    lines: part(11),
    view: () => row(
      col(...RAI_PRACTICE_CARDS),
      col(
        codeBox(RAI_PY_PRACTICE, 'python', 'practice.py'),
        output(RAI_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
