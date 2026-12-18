// 15 · Model Monitoring: knowing when a model in production has stopped being
// right. Why healthy services hide bad models, data quality checks before
// scoring, numeric drift with PSI and the KS test, categorical drift, prediction
// drift while labels are late, performance on rolling windows with calibration
// and noise, covariate drift vs concept drift, alert rules that avoid false
// alarms, monitoring an LLM feature, and responding: retraining, guardrails and
// exporting metrics.
//
// The code runs scikit-learn 1.10.0, SciPy 1.18.1, pandas 3.1.2 and
// prometheus_client (Python 3.13). The credit data is simulated: younger, lower
// income applicants from week 5 (covariate drift) and debt that hurts more from
// week 8 (concept drift). The LLM logs and the judge in part 9 are stand-ins,
// not a real model, and its rupee prices are made up. PSI bands (0.1 and 0.25)
// are the common industry convention, not a law. Every output below was printed
// by running the code. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHY = String.raw`# 1. Why monitor: the service looks healthy while the model's answers get worse week by week
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def applicants(n, week, rng):
    young = 0.30 + (0.04 * (week - 4) if week > 4 else 0)                   # from week 5 the app attracts younger people
    age = np.where(rng.random(n) < young, rng.normal(24, 3, n), rng.normal(45, 10, n)).clip(18, 80)
    income = rng.lognormal(np.log(52000) - (0.03 * (week - 4) if week > 4 else 0), 0.5, n)
    debt = rng.beta(2, 5, n)
    late = rng.poisson(0.6, n)
    channel = rng.choice(['web', 'app', 'branch'], n, p=[0.5, 0.3, 0.2] if week <= 4 else [0.4, 0.5, 0.1])
    harsh = 1.0 + (0.25 * (week - 7) if week > 7 else 0)                     # from week 8 the economy turns: debt hurts more
    logit = -2.2 + 3.0 * harsh * debt + 0.7 * late - 0.6 * np.log(income / 50000) - 0.02 * (age - 40)
    default = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({'age': age, 'income': income, 'debt_ratio': debt, 'late_payments': late,
                         'channel': channel, 'default': default.astype(int)})

FEATURES = ['age', 'income', 'debt_ratio', 'late_payments', 'channel']
def encode(df):
    X = df[FEATURES].copy(); X['channel'] = X['channel'].map({'web': 0, 'app': 1, 'branch': 2}); return X

rng = np.random.default_rng(7)
ref = applicants(20000, 0, rng)                                            # training data = the reference window
model = HistGradientBoostingClassifier(max_iter=200, categorical_features=[4], random_state=0).fit(encode(ref), ref['default'])
weeks = {w: applicants(3000, w, rng) for w in range(1, 13)}
for w, df in weeks.items():
    df['score'] = model.predict_proba(encode(df))[:, 1]
    df['latency_ms'] = rng.gamma(4, 8, len(df))                             # the service itself stays fast
APPROVE = 0.25                                                               # approve a loan if predicted default risk < 25%
def week_stats(df):
    ok = df['score'] < APPROVE
    return df['latency_ms'].quantile(0.95), df['score'].mean(), df['default'].mean(), df.loc[ok, 'default'].mean()
for w in [1, 4, 8, 10, 12]:
    print('week %2d | p95 %2.0f ms | errors 0%% | predicted defaults %4.1f%% | actual %4.1f%% | bad loans among approved %4.1f%%'
          % ((w,) + tuple(v * (1 if i == 0 else 100) for i, v in enumerate(week_stats(weeks[w])))))
print('service dashboards stayed green; bad loans among approved went from %.1f%% to %.1f%%'
      % (100 * week_stats(weeks[1])[3], 100 * week_stats(weeks[12])[3]))`;
const OUT_WHY = String.raw`week  1 | p95 61 ms | errors 0% | predicted defaults 30.7% | actual 32.3% | bad loans among approved 18.7%
week  4 | p95 61 ms | errors 0% | predicted defaults 30.3% | actual 30.2% | bad loans among approved 17.5%
week  8 | p95 63 ms | errors 0% | predicted defaults 32.8% | actual 37.8% | bad loans among approved 20.9%
week 10 | p95 63 ms | errors 0% | predicted defaults 33.9% | actual 47.5% | bad loans among approved 24.5%
week 12 | p95 61 ms | errors 0% | predicted defaults 35.3% | actual 58.5% | bad loans among approved 33.9%
service dashboards stayed green; bad loans among approved went from 18.7% to 33.9%`;
const PY_QUALITY = String.raw`# 2. Data quality checks: catch a broken batch before the model ever scores it
REF_STATS = {c: (ref[c].quantile(0.001), ref[c].quantile(0.999), ref[c].isna().mean()) for c in FEATURES[:4]}
REF_CATS = set(ref['channel'])

def quality_report(df):
    problems = []
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols: problems.append('missing columns %s' % missing_cols)
    for c, (lo, hi, miss) in REF_STATS.items():
        m = df[c].isna().mean()
        if m > miss + 0.01: problems.append('%s: %.1f%% missing (reference %.1f%%)' % (c, 100 * m, 100 * miss))
        out = ((df[c] < lo) | (df[c] > hi)).mean()
        if out > 0.01: problems.append('%s: %.1f%% outside reference range %.3g..%.3g' % (c, 100 * out, lo, hi))
    new = set(df['channel'].dropna()) - REF_CATS
    if new: problems.append('channel: unseen values %s' % sorted(new))
    return problems or ['all checks passed']

good = weeks[6].copy()
bad = weeks[6].copy()
bad.loc[bad['channel'] == 'app', 'income'] /= 1000                     # an upstream team now sends app income in thousands
bad.loc[rng.random(len(bad)) < 0.06, 'age'] = np.nan                   # a form field stopped being required
bad.loc[bad.index[:200], 'channel'] = 'partner'                        # a new sales channel nobody told the model about
print('good batch:', quality_report(good))
print('bad batch:')
for p in quality_report(bad): print('  -', p)
bad_score = model.predict_proba(encode(bad))[:, 1]
print('model still returned %d scores without an error; mean risk %.3f vs %.3f on the good batch'
      % (len(bad_score), bad_score.mean(), good['score'].mean()))
print('approval rate %.1f%% vs %.1f%%' % (100 * (bad_score < APPROVE).mean(), 100 * (good['score'] < APPROVE).mean()))`;
const OUT_QUALITY = String.raw`good batch: ['all checks passed']
bad batch:
  - age: 6.0% missing (reference 0.0%)
  - income: 51.3% outside reference range 1.07e+04..2.37e+05
  - channel: unseen values ['partner']
model still returned 3000 scores without an error; mean risk 0.402 vs 0.316 on the good batch
approval rate 22.6% vs 42.0%`;
const PY_NUMERIC = String.raw`# 3. Numeric drift: PSI and the KS test, feature by feature, against the reference window
from scipy.stats import ks_2samp

def psi(ref_values, new_values, bins=10):
    edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref_values, edges)[0] / len(ref_values)
    n = np.histogram(new_values, edges)[0] / len(new_values)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))

def band(p): return 'stable' if p < 0.1 else ('watch' if p < 0.25 else 'ALERT')

print('PSI per feature (bands: <0.1 stable, 0.1-0.25 watch, >0.25 alert)')
print('week | ' + ' | '.join('%-13s' % c for c in FEATURES[:4]))
for w in [1, 4, 6, 8, 12]:
    cells = []
    for c in FEATURES[:4]:
        p = psi(ref[c], weeks[w][c]); cells.append('%.3f %-7s' % (p, band(p)))
    print('%4d | %s' % (w, ' | '.join(cells)))
for w in [1, 12]:
    ks = ks_2samp(ref['age'], weeks[w]['age'])
    print('KS age week %2d: statistic %.3f, p-value %.2g' % (w, ks.statistic, ks.pvalue))
big = applicants(200000, 0, np.random.default_rng(1)); tiny_shift = big['age'] + 0.3
print('a 0.3-year age shift on 200,000 rows: KS p-value %.2g, PSI %.4f'
      % (ks_2samp(big['age'], tiny_shift).pvalue, psi(big['age'], tiny_shift)))`;
const OUT_NUMERIC = String.raw`PSI per feature (bands: <0.1 stable, 0.1-0.25 watch, >0.25 alert)
week | age           | income        | debt_ratio    | late_payments
   1 | 0.003 stable  | 0.003 stable  | 0.004 stable  | 0.000 stable 
   4 | 0.001 stable  | 0.004 stable  | 0.003 stable  | 0.001 stable 
   6 | 0.026 stable  | 0.012 stable  | 0.003 stable  | 0.001 stable 
   8 | 0.072 stable  | 0.064 stable  | 0.003 stable  | 0.000 stable 
  12 | 0.334 ALERT   | 0.215 watch   | 0.003 stable  | 0.001 stable 
KS age week  1: statistic 0.018, p-value 0.38
KS age week 12: statistic 0.292, p-value 6.5e-197
a 0.3-year age shift on 200,000 rows: KS p-value 4.4e-16, PSI 0.0020`;
const PY_CATEGORY = String.raw`# 4. Categorical drift: the channel mix, a chi-square test and the unseen category
from scipy.stats import chi2_contingency
CATS = ['web', 'app', 'branch']

def cat_psi(ref_col, new_col):
    r = ref_col.value_counts(normalize=True).reindex(CATS, fill_value=0).clip(1e-4)
    n = new_col.value_counts(normalize=True).reindex(CATS, fill_value=0).clip(1e-4)
    return float(((n - r) * np.log(n / r)).sum())

for w in [1, 4, 5, 8]:
    share = weeks[w]['channel'].value_counts(normalize=True).reindex(CATS)
    table = [ref['channel'].value_counts().reindex(CATS).values, weeks[w]['channel'].value_counts().reindex(CATS).values]
    chi2, p, _, _ = chi2_contingency(table)
    print('week %d: web %.0f%% app %.0f%% branch %.0f%% | PSI %.3f | chi-square p %.2g'
          % (w, 100 * share['web'], 100 * share['app'], 100 * share['branch'], cat_psi(ref['channel'], weeks[w]['channel']), p))
print('reference: web %.0f%% app %.0f%% branch %.0f%%' % tuple(100 * ref['channel'].value_counts(normalize=True).reindex(CATS)))
partner = bad[bad['channel'] == 'partner'].copy()
print('encode() turns "partner" into %s, and the model scores it anyway: mean risk %.3f'
      % (encode(partner)['channel'].iloc[0], model.predict_proba(encode(partner))[:, 1].mean()))`;
const OUT_CATEGORY = String.raw`week 1: web 51% app 29% branch 20% | PSI 0.001 | chi-square p 0.25
week 4: web 49% app 30% branch 20% | PSI 0.001 | chi-square p 0.48
week 5: web 39% app 52% branch 10% | PSI 0.207 | chi-square p 4.3e-120
week 8: web 39% app 51% branch 10% | PSI 0.192 | chi-square p 4.6e-112
reference: web 50% app 31% branch 19%
encode() turns "partner" into nan, and the model scores it anyway: mean risk 0.408`;
const PY_PREDS = String.raw`# 5. Prediction drift: watch the model's own outputs while the real labels are still weeks away
LABEL_LAG = 4                                                          # a default only shows up about a month after approval
ref_score = model.predict_proba(encode(ref))[:, 1]
print('reference: mean risk %.3f, approval rate %.1f%%' % (ref_score.mean(), 100 * (ref_score < APPROVE).mean()))
first_alarm = first_rate_alarm = None
ref_rate = (ref_score < APPROVE).mean()
for w in range(1, 13):
    s = weeks[w]['score']
    p = psi(ref_score, s)
    if p > 0.1 and first_alarm is None: first_alarm = w
    if ref_rate - (s < APPROVE).mean() > 0.04 and first_rate_alarm is None: first_rate_alarm = w
    labels = 'labels up to week %d' % (w - LABEL_LAG) if w > LABEL_LAG else 'no labels yet'
    if w in (1, 4, 5, 6, 8, 10, 12):
        print('week %2d | mean risk %.3f | approval %.1f%% | score PSI %.3f %-6s | %s'
              % (w, s.mean(), 100 * (s < APPROVE).mean(), p, band(p), labels))
print('score PSI first left "stable" in week %s; approval rate first fell 4+ points in week %s'
      % (first_alarm, first_rate_alarm))
print('labels for week 8, when the economy turned, only arrive in week %d' % (8 + LABEL_LAG))`;
const OUT_PREDS = String.raw`reference: mean risk 0.305, approval rate 45.0%
week  1 | mean risk 0.307 | approval 44.8% | score PSI 0.003 stable | no labels yet
week  4 | mean risk 0.303 | approval 44.9% | score PSI 0.003 stable | no labels yet
week  5 | mean risk 0.309 | approval 43.4% | score PSI 0.005 stable | labels up to week 1
week  6 | mean risk 0.316 | approval 42.0% | score PSI 0.013 stable | labels up to week 2
week  8 | mean risk 0.328 | approval 39.9% | score PSI 0.024 stable | labels up to week 4
week 10 | mean risk 0.339 | approval 36.4% | score PSI 0.053 stable | labels up to week 6
week 12 | mean risk 0.353 | approval 32.5% | score PSI 0.111 watch  | labels up to week 8
score PSI first left "stable" in week 11; approval rate first fell 4+ points in week 7
labels for week 8, when the economy turned, only arrive in week 12`;
const PY_PERF = String.raw`# 6. Performance once labels arrive: rolling windows, calibration and how noisy small windows are
from sklearn.metrics import brier_score_loss
def perf(df):
    ok = df['score'] < APPROVE
    return (roc_auc_score(df['default'], df['score']), brier_score_loss(df['default'], df['score']),
            df['default'].mean() / df['score'].mean(), df.loc[ok, 'default'].mean())

print('rolling 2-week windows, as seen %d weeks later when the labels exist' % LABEL_LAG)
for end in [2, 4, 6, 8, 10, 12]:
    win = pd.concat([weeks[end - 1], weeks[end]])
    auc, brier, ratio, bad_ok = perf(win)
    print('weeks %2d-%2d | AUC %.3f | Brier %.4f | actual/predicted %.2f | bad among approved %.1f%% | known in week %d'
          % (end - 1, end, auc, brier, ratio, 100 * bad_ok, end + LABEL_LAG))
boot_rng = np.random.default_rng(3)
for n in [300, 3000]:
    vals = [perf(weeks[4].sample(n, replace=True, random_state=int(boot_rng.integers(1e9))))[3] for _ in range(300)]
    print('bad-among-approved from %4d loans, same quiet week: 95%% range %.1f%% to %.1f%%'
          % (n, 100 * np.quantile(vals, 0.025), 100 * np.quantile(vals, 0.975)))`;
const OUT_PERF = String.raw`rolling 2-week windows, as seen 4 weeks later when the labels exist
weeks  1- 2 | AUC 0.703 | Brier 0.1907 | actual/predicted 1.04 | bad among approved 18.7% | known in week 6
weeks  3- 4 | AUC 0.699 | Brier 0.1883 | actual/predicted 1.01 | bad among approved 18.2% | known in week 8
weeks  5- 6 | AUC 0.698 | Brier 0.1900 | actual/predicted 0.98 | bad among approved 18.0% | known in week 10
weeks  7- 8 | AUC 0.710 | Brier 0.2010 | actual/predicted 1.09 | bad among approved 19.5% | known in week 12
weeks  9-10 | AUC 0.735 | Brier 0.2219 | actual/predicted 1.34 | bad among approved 23.5% | known in week 14
weeks 11-12 | AUC 0.732 | Brier 0.2511 | actual/predicted 1.58 | bad among approved 32.7% | known in week 16
bad-among-approved from  300 loans, same quiet week: 95% range 11.5% to 23.8%
bad-among-approved from 3000 loans, same quiet week: 95% range 15.6% to 19.7%`;
const PY_CONCEPT = String.raw`# 7. Covariate drift vs concept drift: did the inputs change, or did the meaning of the inputs change?
def by_debt(df):
    q = pd.cut(df['debt_ratio'], [0, 0.15, 0.3, 0.45, 1.0])
    return df.groupby(q, observed=True).agg(actual=('default', 'mean'), predicted=('score', 'mean'))
ref['score'] = ref_score
print('debt_ratio PSI week 6: %.3f, week 12: %.3f (the inputs barely moved)' % (psi(ref['debt_ratio'], weeks[6]['debt_ratio']), psi(ref['debt_ratio'], weeks[12]['debt_ratio'])))
print('age PSI week 6: %.3f, week 12: %.3f' % (psi(ref['age'], weeks[6]['age']), psi(ref['age'], weeks[12]['age'])))
for name, df in [('reference', ref), ('week 6', weeks[6]), ('week 12', weeks[12])]:
    t = by_debt(df)
    print('%-9s' % name, ' | '.join('debt %s: actual %.2f vs predicted %.2f' % (str(i), r.actual, r.predicted) for i, r in t.iterrows()))
for w in [6, 12]:
    a, b, ratio, _ = perf(weeks[w])
    print('week %2d: actual/predicted %.2f -> %s' % (w, ratio, 'covariate drift only, model still calibrated' if ratio < 1.1 else 'concept drift: same debt, more defaults'))`;
const OUT_CONCEPT = String.raw`debt_ratio PSI week 6: 0.003, week 12: 0.003 (the inputs barely moved)
age PSI week 6: 0.026, week 12: 0.334
reference debt (0.0, 0.15]: actual 0.20 vs predicted 0.20 | debt (0.15, 0.3]: actual 0.27 vs predicted 0.26 | debt (0.3, 0.45]: actual 0.35 vs predicted 0.35 | debt (0.45, 1.0]: actual 0.47 vs predicted 0.46
week 6    debt (0.0, 0.15]: actual 0.20 vs predicted 0.21 | debt (0.15, 0.3]: actual 0.30 vs predicted 0.28 | debt (0.3, 0.45]: actual 0.35 vs predicted 0.35 | debt (0.45, 1.0]: actual 0.46 vs predicted 0.48
week 12   debt (0.0, 0.15]: actual 0.31 vs predicted 0.24 | debt (0.15, 0.3]: actual 0.53 vs predicted 0.31 | debt (0.3, 0.45]: actual 0.71 vs predicted 0.40 | debt (0.45, 1.0]: actual 0.90 vs predicted 0.52
week  6: actual/predicted 1.01 -> covariate drift only, model still calibrated
week 12: actual/predicted 1.66 -> concept drift: same debt, more defaults`;
const PY_ALERTS = String.raw`# 8. Alerting without crying wolf: many features, many tests, and a rule that needs persistence
alarm_rng = np.random.default_rng(11)
N_FEATURES, N_WINDOWS = 40, 200
fired_raw = fired_bonf = fired_psi = fired_persist = 0
for _ in range(N_WINDOWS):
    ref_block = alarm_rng.normal(size=(5000, N_FEATURES))
    cur = [alarm_rng.normal(size=(2000, N_FEATURES)) for _ in range(2)]                 # two windows, no drift at all
    p = np.array([[ks_2samp(ref_block[:, j], c[:, j]).pvalue for j in range(N_FEATURES)] for c in cur])
    ps = np.array([[psi(ref_block[:, j], c[:, j]) for j in range(N_FEATURES)] for c in cur])
    fired_raw += (p[1] < 0.05).any()
    fired_bonf += (p[1] < 0.05 / N_FEATURES).any()
    fired_psi += (ps[1] > 0.1).any()
    fired_persist += ((ps[0] > 0.1) & (ps[1] > 0.1)).any()
print('%d features, %d quiet windows with NO real drift' % (N_FEATURES, N_WINDOWS))
print('alert if any KS p < 0.05:              %3.0f%% of windows' % (100 * fired_raw / N_WINDOWS))
print('alert if any KS p < 0.05/%d (Bonferroni): %3.0f%% of windows' % (N_FEATURES, 100 * fired_bonf / N_WINDOWS))
print('alert if any PSI > 0.1:                %3.0f%% of windows' % (100 * fired_psi / N_WINDOWS))
print('alert if PSI > 0.1 two windows in a row: %3.0f%% of windows' % (100 * fired_persist / N_WINDOWS))
real = [w for w in range(2, 13) if psi(ref['age'], weeks[w - 1]['age']) > 0.1 and psi(ref['age'], weeks[w]['age']) > 0.1]
print('on the real credit data the persistent age rule first fires in week %d' % real[0])`;
const OUT_ALERTS = String.raw`40 features, 200 quiet windows with NO real drift
alert if any KS p < 0.05:               89% of windows
alert if any KS p < 0.05/40 (Bonferroni):   4% of windows
alert if any PSI > 0.1:                  0% of windows
alert if PSI > 0.1 two windows in a row:   0% of windows
on the real credit data the persistent age rule first fires in week 10`;
const PY_LLM = String.raw`# 9. Monitoring an LLM feature: no labels at all, so watch length, refusals, cost, feedback and topics
llm_rng = np.random.default_rng(5)
TOPICS = ['order status', 'refund', 'delivery time', 'product question']
PRICE_IN, PRICE_OUT = 0.08, 0.32                                       # stand-in rupees per 1,000 tokens

def judge(answer_tokens, refused, topic):                              # stand-in for an LLM judge run on a small sample
    return 0.0 if refused else (0.6 if answer_tokens > 450 else 0.9) - (0.2 if topic == 'refund' else 0)

rows = []
for day in range(1, 15):
    prompt_v2 = day >= 9                                               # day 9: a new system prompt ships
    p_topic = [0.4, 0.2, 0.2, 0.2] if day < 11 else [0.25, 0.45, 0.15, 0.15]   # day 11: a refund policy change floods support
    for _ in range(800):
        topic = TOPICS[llm_rng.choice(4, p=p_topic)]
        out = llm_rng.normal(420 if prompt_v2 else 180, 60)
        refused = llm_rng.random() < (0.09 if prompt_v2 and topic == 'refund' else 0.02)
        rows.append({'day': day, 'topic': topic, 'tokens_in': llm_rng.normal(900, 150), 'tokens_out': max(out, 20),
                     'latency_s': 0.4 + max(out, 20) / 90 + llm_rng.exponential(0.2), 'refused': refused,
                     'thumbs_down': llm_rng.random() < (0.05 + (0.04 if prompt_v2 else 0) + (0.05 if refused else 0))})
logs = pd.DataFrame(rows)
ref_topics = logs[logs.day <= 7]['topic'].value_counts(normalize=True).reindex(TOPICS)
for day in [3, 8, 9, 11, 14]:
    d = logs[logs.day == day]
    cost = (d.tokens_in * PRICE_IN + d.tokens_out * PRICE_OUT).sum() / 1000 / len(d) * 1000
    sample = d.sample(16, random_state=day)                            # judge only 2% of traffic
    score = np.mean([judge(r.tokens_out, r.refused, r.topic) for r in sample.itertuples()])
    tp = d['topic'].value_counts(normalize=True).reindex(TOPICS).clip(1e-4)
    topic_psi = float(((tp - ref_topics) * np.log(tp / ref_topics)).sum())
    print('day %2d | out tokens %3.0f | p95 latency %.1fs | refusals %.1f%% | thumbs down %.1f%% | cost %.0f rupees/1k req | judge %.2f | topic PSI %.3f'
          % (day, d.tokens_out.mean(), d.latency_s.quantile(0.95), 100 * d.refused.mean(), 100 * d.thumbs_down.mean(), cost, score, topic_psi))`;
const OUT_LLM = String.raw`day  3 | out tokens 178 | p95 latency 3.8s | refusals 2.1% | thumbs down 4.2% | cost 129 rupees/1k req | judge 0.85 | topic PSI 0.001
day  8 | out tokens 179 | p95 latency 3.8s | refusals 2.1% | thumbs down 5.2% | cost 129 rupees/1k req | judge 0.88 | topic PSI 0.003
day  9 | out tokens 424 | p95 latency 6.5s | refusals 3.8% | thumbs down 8.5% | cost 207 rupees/1k req | judge 0.61 | topic PSI 0.001
day 11 | out tokens 422 | p95 latency 6.4s | refusals 7.8% | thumbs down 8.2% | cost 207 rupees/1k req | judge 0.63 | topic PSI 0.355
day 14 | out tokens 421 | p95 latency 6.4s | refusals 4.4% | thumbs down 10.4% | cost 206 rupees/1k req | judge 0.67 | topic PSI 0.411`;
const PY_RESPOND = String.raw`# 10. Responding: retrain on recent labelled data, export the metrics, and know which tool does what
from prometheus_client import CollectorRegistry, Gauge, generate_latest
recent = pd.concat([weeks[w] for w in range(5, 9)])                    # in week 12 the labels exist up to week 8
new_model = HistGradientBoostingClassifier(max_iter=200, categorical_features=[4], random_state=0).fit(
    encode(pd.concat([ref.sample(8000, random_state=0), recent])), pd.concat([ref.sample(8000, random_state=0), recent])['default'])
test = pd.concat([weeks[11], weeks[12]])
latest = pd.concat([weeks[7], weeks[8]])                               # newest labelled weeks
old_latest = model.predict_proba(encode(latest))[:, 1]
cuts = np.linspace(0.05, 0.25, 41)
target = 0.175                                                         # the bad rate the business signed off at launch
tight = max(t for t in cuts if latest['default'][old_latest < t].mean() <= target)
def report(name, scores, cut):
    ok = scores < cut
    print('%-21s | predicted %.1f%% actual %.1f%% | approval %.1f%% | bad among approved %.1f%%'
          % (name, 100 * scores.mean(), 100 * test['default'].mean(), 100 * ok.mean(), 100 * test.loc[ok, 'default'].mean()))
old_s, new_s = model.predict_proba(encode(test))[:, 1], new_model.predict_proba(encode(test))[:, 1]
print('weeks 11-12, judged when their labels arrive:')
report('old model, cut 0.25', old_s, APPROVE)
report('retrained, cut 0.25', new_s, APPROVE)
report('old model, cut %.3f' % tight, old_s, tight)
reg = CollectorRegistry()
g_psi = Gauge('model_feature_psi', 'PSI of a feature vs the reference window', ['model', 'feature'], registry=reg)
g_score = Gauge('model_mean_score', 'Mean predicted default risk this window', ['model'], registry=reg)
for c in FEATURES[:4]: g_psi.labels('credit-v1', c).set(round(psi(ref[c], weeks[12][c]), 3))
g_score.labels('credit-v1').set(round(weeks[12]['score'].mean(), 3))
for line in generate_latest(reg).decode().splitlines():
    if not line.startswith('#'): print(line)`;
const OUT_RESPOND = String.raw`weeks 11-12, judged when their labels arrive:
old model, cut 0.25   | predicted 35.3% actual 55.8% | approval 32.9% | bad among approved 32.7%
retrained, cut 0.25   | predicted 35.8% actual 55.8% | approval 30.5% | bad among approved 32.6%
old model, cut 0.210  | predicted 35.3% actual 55.8% | approval 24.3% | bad among approved 29.4%
model_feature_psi{feature="age",model="credit-v1"} 0.334
model_feature_psi{feature="income",model="credit-v1"} 0.215
model_feature_psi{feature="debt_ratio",model="credit-v1"} 0.003
model_feature_psi{feature="late_payments",model="credit-v1"} 0.001
model_mean_score{model="credit-v1"} 0.353`;
const MON_PY_PRACTICE = String.raw`# Solutions to the practice exercises (only math is imported).
import math

# P1. PSI by hand: channel shares were web 50%, app 30%, branch 20% at training time and are now 40%, 50%, 10%.
ref, cur = [0.5, 0.3, 0.2], [0.4, 0.5, 0.1]
psi = sum((c - r) * math.log(c / r) for r, c in zip(ref, cur))
print(f'P1 PSI = {psi:.3f}, above 0.1 so "watch", close to the 0.25 alert line')

# P2. False alarms: 40 features, each tested at p < 0.05 every day, no real drift. Chance of at least one alarm a day?
#     With Bonferroni (0.05 / 40)? Expected false alarm days in a 30-day month for each?
raw, bonf = 1 - 0.95 ** 40, 1 - (1 - 0.05 / 40) ** 40
print(f'P2 raw {raw:.0%} of days ({30 * raw:.0f} a month) | Bonferroni {bonf:.1%} ({30 * bonf:.1f} a month)')

# P3. Label lag: a default is known 30 days after approval and you want 14 days of labelled loans to judge.
#     180 loans approved a day; the bad rate jumps from 18% to 30% on day 0. Extra bad loans before the drop is measurable?
days = 30 + 14
print(f'P3 first measurable on day {days} | about {180 * days * (0.30 - 0.18):.0f} extra bad loans by then: watch early proxies')

# P4. Noise: the bad rate among approved is 18%. 95% range on 135 approved loans, and on 1,350?
for n in (135, 1350):
    se = math.sqrt(0.18 * 0.82 / n)
    print(f'P4 n={n}: 18% +/- {1.96 * se:.1%}  ({0.18 - 1.96 * se:.1%} to {0.18 + 1.96 * se:.1%})')

# P5. LLM cost: 800 requests a day, 900 input tokens at 0.08 rupees per 1,000 and output tokens at 0.32 per 1,000.
#     A prompt change takes output from 180 to 420 tokens. Daily cost before and after, and the extra per 30 days?
before = 800 * (900 * 0.08 + 180 * 0.32) / 1000
after = 800 * (900 * 0.08 + 420 * 0.32) / 1000
print(f'P5 {before:.0f} -> {after:.0f} rupees a day | +{30 * (after - before):.0f} rupees a month, with no error anywhere')`;
const MON_OUT_PRACTICE = String.raw`P1 PSI = 0.194, above 0.1 so "watch", close to the 0.25 alert line
P2 raw 87% of days (26 a month) | Bonferroni 4.9% (1.5 a month)
P3 first measurable on day 44 | about 950 extra bad loans by then: watch early proxies
P4 n=135: 18% +/- 6.5%  (11.5% to 24.5%)
P4 n=1350: 18% +/- 2.0%  (16.0% to 20.0%)
P5 104 -> 165 rupees a day | +1843 rupees a month, with no error anywhere`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['why monitor', PY_WHY],
  ['data quality checks', PY_QUALITY],
  ['numeric drift with PSI and KS', PY_NUMERIC],
  ['categorical drift', PY_CATEGORY],
  ['prediction drift', PY_PREDS],
  ['performance with labels', PY_PERF],
  ['covariate vs concept drift', PY_CONCEPT],
  ['alerting without false alarms', PY_ALERTS],
  ['monitoring an LLM feature', PY_LLM],
  ['responding and exporting metrics', PY_RESPOND],
  ['practice: solutions', MON_PY_PRACTICE],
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

const MON_QA = [
  card('1. Why monitor a model when the service is healthy?', 'Service metrics (latency, errors, uptime) say the API answers; they say nothing about whether the answers are still right. In step 1 p95 latency stayed near 61 ms with no errors for 12 weeks, while actual defaults rose to 58.5% against a predicted 35.3%, and bad loans among approved went from 18.7% to 33.9%. Models fail silently, so you monitor data, predictions and outcomes too.'),
  card('2. What are the layers of model monitoring?', 'Four layers, cheapest first: service health (latency, errors, throughput), data quality (schema, missing values, ranges, new categories), drift (inputs and predictions vs a reference window) and performance (metrics once labels arrive), plus business metrics such as approval rate and bad rate. Each layer catches problems the others miss and they arrive at different speeds.'),
  card('3. What do data quality checks catch?', 'Broken pipelines rather than a changing world: a missing column, a field that stopped being required, a unit change, an unseen category. In step 2 the bad batch had 6% missing age, 51.3% of income outside the reference range (income sent in thousands) and a new "partner" channel, and the model still returned 3,000 scores with no error, cutting approval from 42.0% to 22.6%. Run these checks before scoring, and block or quarantine bad batches.'),
  card('4. What is PSI and how do you read it?', 'Population Stability Index: bin the reference data (often 10 quantile bins), compare the share of new data in each bin, and sum (new - ref) x ln(new / ref). Common bands are below 0.1 stable, 0.1 to 0.25 watch, above 0.25 alert. In step 3 age reached 0.334 and income 0.215 by week 12, while debt_ratio stayed at 0.003. PSI works for categories too (channel PSI 0.207 in step 4).'),
  card('5. Why not just use a KS test or a chi-square test?', 'With large samples the p-value flags tiny, harmless shifts: a 0.3-year age shift on 200,000 rows gave a KS p-value of 4.4e-16 but PSI 0.002 (step 3). With 40 features tested at p < 0.05, 89% of quiet windows raised at least one alert (step 8). Use effect sizes (PSI, KS statistic, Wasserstein distance) with thresholds, correct for many tests, and require persistence.'),
  card('6. What do you do when labels arrive late?', 'Watch proxies until outcomes exist: prediction drift (score distribution, mean score) and business metrics such as approval rate (step 5). The approval rate fell 4+ points in week 7, but labels for week 8, when the economy turned, only arrived in week 12. Once labels land, compute performance on rolling windows and compare with the reference, and look for faster partial labels such as early missed payments.'),
  card('7. Covariate drift vs concept drift?', 'Covariate drift: the inputs P(X) change but the relationship P(y | X) holds, so the model can stay correct (week 6, actual/predicted 1.01). Concept drift: the relationship itself changes, so the same input now means something else (week 12, actual/predicted 1.66; high-debt applicants defaulted 90% vs a predicted 52%, while debt_ratio PSI stayed 0.003). Input drift monitoring cannot see concept drift; only labels or label proxies can (step 7).'),
  card('8. Why did AUC not fall even though the model got worse?', 'AUC measures ranking, not calibration. The model still ranked risky applicants above safe ones (AUC about 0.73), but its probabilities were far too low, so a fixed approval cut-off let in many more bad loans (step 6). Monitor calibration (actual vs predicted rate, Brier score) and the business metric the threshold drives, not only AUC. Also size windows so the noise is smaller than the change you care about: 300 loans gave a range of 11.5% to 23.8%.'),
  card('9. How do you monitor an LLM feature?', 'There are rarely labels, so watch operational and quality signals: output tokens, latency, cost, refusal rate, user feedback such as thumbs down, a small judged sample, and the topic mix of requests (step 9). A new system prompt doubled output tokens (178 to 424), raised p95 latency to 6.5s and cost from 129 to 207 rupees per 1,000 requests, and the judged score fell to 0.61; a policy change moved the topic PSI to 0.355. Tag every log with the prompt and model version so you can tie a change to a deploy.'),
  card('10. What do you do when monitoring fires?', 'Triage first: is it a data bug (fix the pipeline, block the batch), covariate drift (often watch only) or concept drift (act). Responses include a business guardrail such as a tighter threshold, recalibration, retraining on recent labelled data, or rolling back (step 10). Here retraining on labels up to week 8 barely helped (32.6% bad among approved) because the drift outran the labels; tightening the cut-off to 0.21 brought it to 29.4% at the cost of approval. Export metrics (Prometheus gauges) to dashboards and alerts, and use tools like Evidently, WhyLabs, Arize or Grafana rather than ad-hoc scripts.'),
];

const MON_PRACTICE_CARDS = [
  card('P1. PSI by hand', 'Channel shares were web 50%, app 30%, branch 20% at training time and are now 40%, 50%, 10%. What is the PSI, and which band is it in?'),
  card('P2. False alarms', 'You test 40 features at p < 0.05 every day with no real drift. What is the chance of at least one alarm a day, and with Bonferroni? How many false alarm days a month?'),
  card('P3. Label lag', 'Defaults are known 30 days after approval and you need 14 days of labelled loans. 180 loans are approved a day and the bad rate jumps from 18% to 30%. When can you measure it, and how many extra bad loans by then?'),
  card('P4. Noise', 'The bad rate among approved loans is 18%. What is the 95% range on 135 approved loans, and on 1,350?'),
  card('P5. LLM cost', '800 requests a day, 900 input tokens at 0.08 rupees per 1,000, output at 0.32 per 1,000. A prompt change takes output from 180 to 420 tokens. Daily cost before and after, and the extra per month?'),
  card('Say it out loud', 'In one minute: “Your credit model’s dashboards are green but losses are rising. How do you find out why, and what do you put in place so it doesn’t happen again?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '15-model-monitoring',
  code,
  factsTitle: 'Model Monitoring',
  factsFoot: 'A model can fail silently while the service stays healthy. Monitor in layers: data quality before scoring, drift in inputs and predictions against a reference window, performance and calibration once labels arrive, and business metrics. Tell covariate drift from concept drift, build alerts that need effect size and persistence, and decide in advance how to respond.',
  steps: [
  {
    label: 'Why monitor',
    title: 'Why monitor: the API stayed fast and error-free while the loans it approved got much worse',
    kind: 'Concept',
    body: [
      'A credit model was trained on 20,000 applicants and then scored <strong>3,000 applicants a week</strong> for 12 weeks. It approves a loan when the predicted chance of default is below 25%.',
      'Every service dashboard stayed green: p95 latency about <strong>61 ms</strong> and no errors. But in week 12 the model predicted <strong>35.3%</strong> defaults while <strong>58.5%</strong> actually defaulted, and bad loans among approved ones rose from <strong>18.7% to 33.9%</strong>.',
      'Models do not crash when the world changes; they keep answering, just wrongly. <strong>Model monitoring</strong> watches the data, the predictions and the outcomes, not only the server.',
    ],
    example: { title: 'Four layers to watch', steps: [
      'Service: latency, errors, throughput',
      'Data quality: schema, missing, ranges',
      'Drift: inputs and predictions',
      'Performance and business metrics',
    ] },
    note: { title: 'In practice', text: 'Agree on a reference window (usually the training or validation data) and a few business metrics before launch. Monitoring without a reference has nothing to compare against.' },
    plain: [
      { term: 'silent failure', means: 'Wrong answers with no error.', everyday: 'A clock that runs but shows the wrong time.', ai: 'AUC fine, losses up.' },
      { term: 'reference window', means: 'The data you compare against.', everyday: 'A baseline photo.', ai: 'Training data.' },
      { term: 'bad rate', means: 'Share of approved loans that default.', everyday: 'Share of bad apples in the basket.', ai: '18.7% → 33.9%.' },
    ],
    lines: part(1),
    facts: [
      { label: 'p95 latency', value: '61 ms' },
      { label: 'Predicted defaults wk 12', value: '35.3%' },
      { label: 'Actual defaults wk 12', value: '58.5%', hot: true },
      { label: 'Bad among approved', value: '18.7% → 33.9%' },
    ],
    view: () => row(
      table({ title: 'week by week', cols: ['predicted', 'actual', 'bad among approved'],
        rows: [['30.7%', '32.3%', '18.7%'], ['30.3%', '30.2%', '17.5%'], ['32.8%', '37.8%', '20.9%'], ['33.9%', '47.5%', '24.5%'], ['35.3%', '58.5%', '33.9%']],
        lead: (i) => ['week 1', 'week 4', 'week 8', 'week 10', 'week 12'][i], rowTone: (i) => (i === 4 ? 'drop' : '') }),
      col(codeBox(PY_WHY, 'python', 'why_monitor.py'), output(OUT_WHY, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Data quality',
    title: 'Data quality checks: catch a broken batch before the model scores it',
    kind: 'Step',
    body: [
      'Many production problems are <strong>broken pipelines</strong>, not a changing world. The checks compare each batch with the reference: expected columns, missing rate, values inside the reference range, and known categories.',
      'The bad batch had <strong>6.0%</strong> missing age (a form field stopped being required), <strong>51.3%</strong> of incomes outside the reference range (an upstream team sent app income in thousands) and an unseen channel <strong>partner</strong>.',
      'The model still returned <strong>3,000 scores without an error</strong>. Mean risk jumped from 0.316 to 0.402 and approvals fell from <strong>42.0% to 22.6%</strong>. Checks like these run before scoring and can block or quarantine a batch.',
    ],
    example: { title: 'Checks before scoring', steps: [
      'Schema: columns and types',
      'Missing rate vs reference',
      'Ranges vs reference',
      'Unseen categories',
    ] },
    note: { title: 'In practice', text: 'Write the checks as a data contract with the team that produces the data, and run them in the pipeline (for example with Great Expectations, pandera or Evidently tests). A failing check should page the data owner, not just the ML team.' },
    plain: [
      { term: 'data quality', means: 'Is the batch well formed?', everyday: 'Checking a delivery before signing.', ai: 'Missing, ranges.' },
      { term: 'unit change', means: 'Same field, new unit.', everyday: 'Grams sent as kilograms.', ai: 'Income in thousands.' },
      { term: 'quarantine', means: 'Hold a bad batch aside.', everyday: 'Putting a suspicious parcel aside.', ai: 'Do not score it.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Missing age', value: '6.0%' },
      { label: 'Income out of range', value: '51.3%', hot: true },
      { label: 'Errors raised by model', value: '0' },
      { label: 'Approval', value: '42.0% → 22.6%' },
    ],
    view: () => row(
      table({ title: 'bad batch checks', cols: ['found', 'cause'],
        rows: [['6.0% missing', 'field no longer required'], ['51.3% out of range', 'sent in thousands'], ['"partner"', 'new sales channel'], ['42.0% → 22.6%', 'silent damage']],
        lead: (i) => ['age', 'income', 'channel', 'approval rate'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_QUALITY, 'python', 'quality.py'), output(OUT_QUALITY, { title: 'Output', tone: (i) => (i >= 2 && i <= 4 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Numeric drift',
    title: 'Numeric drift: PSI per feature against the reference, and why the p-value alone misleads',
    kind: 'Step',
    body: [
      '<strong>PSI</strong> (Population Stability Index) splits the reference into 10 quantile bins, measures what share of the new data lands in each, and sums (new − ref) × ln(new / ref). The usual bands are <strong>below 0.1 stable, 0.1 to 0.25 watch, above 0.25 alert</strong>.',
      'By week 12, age reached <strong>0.334</strong> and income <strong>0.215</strong>, while debt_ratio stayed at <strong>0.003</strong>. The KS test compares whole distributions: for age, statistic 0.018 in week 1 and 0.292 in week 12.',
      'P-values shrink with sample size. A harmless <strong>0.3-year</strong> age shift on 200,000 rows gave a KS p-value of <strong>4.4e-16</strong> but PSI only 0.002. Judge drift by its size (PSI, KS statistic, Wasserstein distance), not by the p-value.',
    ],
    example: { title: 'Drift measures', steps: [
      'PSI with quantile bins',
      'KS statistic for numbers',
      'Wasserstein distance',
      'Jensen-Shannon divergence',
    ] },
    note: { title: 'In practice', text: 'Compute drift on a fixed window (a day or a week) with enough rows. Use the training data or a clean validation month as the reference, and refresh it on purpose after a retrain, never automatically.' },
    plain: [
      { term: 'PSI', means: 'How much a distribution moved.', everyday: 'How far the crowd shifted in a stadium.', ai: 'age 0.334.' },
      { term: 'KS test', means: 'Largest gap between two cumulative curves.', everyday: 'The widest gap between two lines.', ai: 'statistic 0.292.' },
      { term: 'effect size', means: 'How big a change is.', everyday: 'Not just "different" but "how different".', ai: 'PSI, not p.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Age PSI wk 12', value: '0.334', hot: true },
      { label: 'Income PSI wk 12', value: '0.215' },
      { label: 'Debt PSI wk 12', value: '0.003' },
      { label: 'Tiny shift p-value', value: '4.4e-16' },
    ],
    view: () => row(
      table({ title: 'PSI by week', cols: ['age', 'income', 'debt_ratio'],
        rows: [['0.003', '0.003', '0.004'], ['0.001', '0.004', '0.003'], ['0.026', '0.012', '0.003'], ['0.072', '0.064', '0.003'], ['0.334', '0.215', '0.003']],
        lead: (i) => ['week 1', 'week 4', 'week 6', 'week 8', 'week 12'][i], rowTone: (i) => (i === 4 ? 'drop' : '') }),
      col(codeBox(PY_NUMERIC, 'python', 'numeric_drift.py'), output(OUT_NUMERIC, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 9 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Categorical drift',
    title: 'Categorical drift: the channel mix moved in week 5, and an unseen category was scored silently',
    kind: 'Step',
    body: [
      'For categories, compare the <strong>share of each value</strong>. The reference was web 50%, app 31%, branch 19%. In week 5 a marketing push moved it to <strong>web 39%, app 52%, branch 10%</strong>.',
      'Channel PSI jumped from 0.001 to <strong>0.207</strong> (watch), and a chi-square test gave p = 4.3e-120. Weeks 1 and 4 stayed near 0.001.',
      'Unseen categories are worse: encode() turned <strong>partner</strong> into <strong>nan</strong>, and the model treated it as missing and scored it anyway (mean risk 0.408). Alert on any unseen value, and decide in advance whether to block it or route it to review.',
    ],
    example: { title: 'Category checks', steps: [
      'Share of each value',
      'PSI or chi-square',
      'Unseen values',
      'Very rare values grouped',
    ] },
    note: { title: 'In practice', text: 'Group rare values into "other" before computing PSI, or tiny categories create huge noise. For high-cardinality fields such as product IDs, watch the share of the top values and the share of new values instead.' },
    plain: [
      { term: 'categorical drift', means: 'The mix of values changed.', everyday: 'More customers by app than by phone.', ai: 'app 31% → 52%.' },
      { term: 'chi-square test', means: 'Are counts from the same mix?', everyday: 'Comparing two bags of sweets.', ai: 'p 4.3e-120.' },
      { term: 'unseen category', means: 'A value training never had.', everyday: 'A coin the vending machine has never seen.', ai: '"partner".' },
    ],
    lines: part(4),
    facts: [
      { label: 'Reference app share', value: '31%' },
      { label: 'Week 5 app share', value: '52%' },
      { label: 'Channel PSI wk 5', value: '0.207', hot: true },
      { label: '"partner" encoded as', value: 'nan' },
    ],
    view: () => row(
      table({ title: 'channel mix', cols: ['web', 'app', 'branch', 'PSI'],
        rows: [['50%', '31%', '19%', '-'], ['51%', '29%', '20%', '0.001'], ['49%', '30%', '20%', '0.001'], ['39%', '52%', '10%', '0.207'], ['39%', '51%', '10%', '0.192']],
        lead: (i) => ['reference', 'week 1', 'week 4', 'week 5', 'week 8'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_CATEGORY, 'python', 'category_drift.py'), output(OUT_CATEGORY, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Prediction drift',
    title: 'Prediction drift: watch the model’s outputs while the real outcomes are still weeks away',
    kind: 'Step',
    body: [
      'A default only shows up about <strong>4 weeks</strong> after approval, so in week 8 you only know outcomes up to week 4. Until labels arrive you watch <strong>proxies</strong>: the score distribution and business numbers driven by it.',
      'Score PSI moved slowly (<strong>0.024</strong> in week 8, first above 0.1 in <strong>week 11</strong>). The approval rate was the earlier signal: it fell from 45.0% and first dropped <strong>4+ points in week 7</strong>.',
      'Labels for week 8, when the economy turned, only arrived in <strong>week 12</strong>. Prediction drift tells you something changed; it cannot tell you whether the model is now right or wrong.',
    ],
    example: { title: 'Proxies before labels', steps: [
      'Mean score and score PSI',
      'Approval or positive rate',
      'Share near the threshold',
      'Early partial outcomes',
    ] },
    note: { title: 'In practice', text: 'Look for faster partial labels: a first missed payment after 30 days, a chargeback, a support ticket, a user who reverts an AI edit. A weak label next week beats a perfect label next quarter.' },
    plain: [
      { term: 'label lag', means: 'Time until the true outcome is known.', everyday: 'Waiting for exam results.', ai: '4 weeks.' },
      { term: 'prediction drift', means: 'The model’s outputs changed.', everyday: 'The thermometer reads hotter.', ai: 'score PSI.' },
      { term: 'proxy metric', means: 'Early stand-in for the real one.', everyday: 'Dark clouds before rain.', ai: 'approval rate.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Label lag', value: '4 weeks' },
      { label: 'Approval alarm', value: 'week 7', hot: true },
      { label: 'Score PSI > 0.1', value: 'week 11' },
      { label: 'Week 8 labels known', value: 'week 12' },
    ],
    view: () => row(
      table({ title: 'what you can see each week', cols: ['approval', 'score PSI', 'labels'],
        rows: [['44.8%', '0.003', 'none'], ['42.0%', '0.013', 'to week 2'], ['39.9%', '0.024', 'to week 4'], ['36.4%', '0.053', 'to week 6'], ['32.5%', '0.111', 'to week 8']],
        lead: (i) => ['week 1', 'week 6', 'week 8', 'week 10', 'week 12'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_PREDS, 'python', 'prediction_drift.py'), output(OUT_PREDS, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : i === 9 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Performance',
    title: 'Performance once labels arrive: AUC held up while calibration and the bad rate broke',
    kind: 'Step',
    body: [
      'With labels you compute real metrics on <strong>rolling windows</strong>, here 2 weeks, known 4 weeks later. AUC went from 0.703 to <strong>0.732</strong>: the model still ranked risky people above safe ones.',
      'But <strong>calibration</strong> broke. Actual defaults over predicted went from 1.04 to <strong>1.58</strong>, the Brier score rose from 0.1907 to <strong>0.2511</strong>, and bad loans among approved reached <strong>32.7%</strong>. A fixed cut-off depends on probabilities being right.',
      'Small windows are noisy. In the same quiet week, bad-among-approved from <strong>300 loans</strong> ranged <strong>11.5% to 23.8%</strong>; from 3,000 loans, 15.6% to 19.7%. Size windows so the noise is smaller than the change you care about.',
    ],
    example: { title: 'Metrics with labels', steps: [
      'Ranking: AUC',
      'Calibration: actual / predicted, Brier',
      'Business: bad rate, approvals',
      'Slices: channel, age band',
    ] },
    note: { title: 'In practice', text: 'Always show a performance metric with its window size or a confidence range. Break results down by slice (channel, region, new vs returning users), because an average can hide one group that is failing.' },
    plain: [
      { term: 'calibration', means: 'Do predicted probabilities match reality?', everyday: 'A weather app’s 30% means rain 3 days in 10.', ai: '1.58 ratio.' },
      { term: 'Brier score', means: 'Mean squared error of probabilities.', everyday: 'How far off each forecast was.', ai: '0.1907 → 0.2511.' },
      { term: 'rolling window', means: 'The last N weeks, moved forward.', everyday: 'A moving average.', ai: '2 weeks.' },
    ],
    lines: part(6),
    facts: [
      { label: 'AUC', value: '0.703 → 0.732' },
      { label: 'Actual / predicted', value: '1.04 → 1.58', hot: true },
      { label: 'Brier', value: '0.1907 → 0.2511' },
      { label: '300-loan range', value: '11.5% to 23.8%' },
    ],
    view: () => row(
      table({ title: '2-week windows', cols: ['AUC', 'actual / pred', 'bad approved'],
        rows: [['0.703', '1.04', '18.7%'], ['0.699', '1.01', '18.2%'], ['0.698', '0.98', '18.0%'], ['0.710', '1.09', '19.5%'], ['0.735', '1.34', '23.5%'], ['0.732', '1.58', '32.7%']],
        lead: (i) => ['wk 1-2', 'wk 3-4', 'wk 5-6', 'wk 7-8', 'wk 9-10', 'wk 11-12'][i], rowTone: (i) => (i === 5 ? 'drop' : '') }),
      col(codeBox(PY_PERF, 'python', 'performance.py'), output(OUT_PERF, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Concept drift',
    title: 'Covariate drift vs concept drift: the inputs changed, or what the inputs mean changed',
    kind: 'Step',
    body: [
      '<strong>Covariate drift</strong>: the inputs P(X) change but the link P(y | X) holds. In week 6 age had drifted (PSI 0.026 and rising), yet actual/predicted was <strong>1.01</strong>: the model was still right for the new people.',
      '<strong>Concept drift</strong>: the link itself changes. In week 12 debt_ratio had not moved (PSI <strong>0.003</strong>), but applicants with debt above 0.45 defaulted <strong>90%</strong> of the time against a predicted <strong>52%</strong>. Same debt, new meaning.',
      'Input drift monitoring <strong>cannot see concept drift</strong>; only labels or label proxies can. Covariate drift often needs watching, concept drift needs action.',
    ],
    example: { title: 'Kinds of drift', steps: [
      'Data bug: the pipeline broke',
      'Covariate: P(X) changed',
      'Prior: P(y) changed',
      'Concept: P(y | X) changed',
    ] },
    note: { title: 'In practice', text: 'Concept drift is often sudden (a policy, a price change, a pandemic) or seasonal. When you know an event is coming, plan a check of labels or proxies right after it rather than waiting for a scheduled review.' },
    plain: [
      { term: 'covariate drift', means: 'Different inputs, same rules.', everyday: 'New customers, same shop rules.', ai: 'age PSI up.' },
      { term: 'concept drift', means: 'Same inputs, new rules.', everyday: 'The same exam answers now marked differently.', ai: '0.90 vs 0.52.' },
      { term: 'prior shift', means: 'The base rate changed.', everyday: 'More rain this season.', ai: 'Default rate up.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Debt PSI wk 12', value: '0.003' },
      { label: 'Week 6 actual / pred', value: '1.01' },
      { label: 'Week 12 actual / pred', value: '1.66', hot: true },
      { label: 'High debt: actual vs pred', value: '0.90 vs 0.52' },
    ],
    view: () => row(
      table({ title: 'default rate by debt band', cols: ['reference', 'week 6', 'week 12', 'predicted wk 12'],
        rows: [['0.20', '0.20', '0.31', '0.24'], ['0.27', '0.30', '0.53', '0.31'], ['0.35', '0.35', '0.71', '0.40'], ['0.47', '0.46', '0.90', '0.52']],
        lead: (i) => ['0-0.15', '0.15-0.3', '0.3-0.45', '0.45-1'][i], rowTone: (i) => (i === 3 ? 'drop' : '') }),
      col(codeBox(PY_CONCEPT, 'python', 'concept_drift.py'), output(OUT_CONCEPT, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 4 || i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Alerting',
    title: 'Alerting without crying wolf: many tests fire on noise, so use effect size and persistence',
    kind: 'Step',
    body: [
      'Test 40 features at p &lt; 0.05 on 200 quiet windows with <strong>no real drift</strong>, and <strong>89%</strong> of windows still raise an alert. Teams stop reading alerts that are almost always false.',
      'A <strong>Bonferroni</strong> correction (p &lt; 0.05 / 40) brought that to <strong>4%</strong>. A PSI threshold of 0.1 raised <strong>0%</strong> because it measures size, and requiring <strong>two windows in a row</strong> adds more protection.',
      'On the real credit data, the persistent rule on age first fired in <strong>week 10</strong>. Good alerts are few, owned by someone, tied to a runbook, and tuned on past quiet periods.',
    ],
    example: { title: 'A good alert rule', steps: [
      'Effect size over a threshold',
      'Corrected for many tests',
      'Persists for 2+ windows',
      'Has an owner and a runbook',
    ] },
    note: { title: 'In practice', text: 'Split alerts by severity: a data quality failure pages someone now, drift on an important feature opens a ticket, and drift on minor features goes into a weekly report. Weight features by importance so the ones the model leans on matter more.' },
    plain: [
      { term: 'false alarm', means: 'An alert with nothing wrong.', everyday: 'A smoke alarm set off by toast.', ai: '89% of windows.' },
      { term: 'Bonferroni', means: 'Divide the threshold by the number of tests.', everyday: 'Raising the bar when you take many shots.', ai: '0.05 / 40.' },
      { term: 'persistence', means: 'Must repeat before it fires.', everyday: 'Two strikes before calling it.', ai: '2 windows in a row.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Any p < 0.05', value: '89% of windows', hot: true },
      { label: 'Bonferroni', value: '4%' },
      { label: 'PSI > 0.1, twice', value: '0%' },
      { label: 'Real age alarm', value: 'week 10' },
    ],
    view: () => row(
      table({ title: 'alerts on 200 quiet windows', cols: ['false alarm rate'],
        rows: [['89%'], ['4%'], ['0%'], ['0%']],
        lead: (i) => ['any KS p < 0.05', 'KS p < 0.05/40', 'any PSI > 0.1', 'PSI > 0.1 twice'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_ALERTS, 'python', 'alerting.py'), output(OUT_ALERTS, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'LLM monitoring',
    title: 'Monitoring an LLM feature: tokens, latency, cost, refusals, feedback, a judged sample and topics',
    kind: 'Step',
    body: [
      'An LLM support bot rarely has labels, so you watch <strong>signals</strong> per day: output tokens, latency, cost, refusal rate, thumbs down, a <strong>small judged sample</strong> (here 2% of traffic) and the mix of topics users ask about.',
      'On day 9 a new system prompt shipped. Output tokens jumped from <strong>179 to 424</strong>, p95 latency from 3.8 to <strong>6.5 s</strong>, cost from <strong>129 to 207</strong> rupees per 1,000 requests, thumbs down from 5.2% to 8.5%, and the judged score fell from 0.88 to <strong>0.61</strong>.',
      'On day 11 a refund policy change moved what users asked: topic PSI went to <strong>0.355</strong> and refusals rose to 7.8%. Nothing errored. Tag every log with the prompt and model version so you can tie a change to a deploy.',
    ],
    example: { title: 'LLM signals', steps: [
      'Tokens, latency, cost',
      'Refusals and errors',
      'User feedback',
      'Judged sample and topic mix',
    ] },
    note: { title: 'In practice', text: 'Log the prompt version, model name, input and output tokens and latency on every call (OpenTelemetry GenAI conventions, Langfuse, LangSmith or MLflow tracing), then build daily views. Re-run your offline eval set on each prompt change before it ships.' },
    plain: [
      { term: 'refusal rate', means: 'Share of answers that decline.', everyday: 'How often the help desk says "I can’t help".', ai: '2.1% → 7.8%.' },
      { term: 'judged sample', means: 'A small share scored by a judge.', everyday: 'A taster checking a few plates.', ai: '2% of traffic.' },
      { term: 'topic drift', means: 'Users ask about different things.', everyday: 'Everyone calls about the same outage.', ai: 'topic PSI 0.355.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Output tokens', value: '179 → 424' },
      { label: 'Cost per 1k requests', value: '129 → 207 rupees', hot: true },
      { label: 'Judged score', value: '0.88 → 0.61' },
      { label: 'Topic PSI day 11', value: '0.355' },
    ],
    view: () => row(
      table({ title: 'daily LLM signals (stand-in data)', cols: ['tokens out', 'refusals', 'judge', 'topic PSI'],
        rows: [['178', '2.1%', '0.85', '0.001'], ['179', '2.1%', '0.88', '0.003'], ['424', '3.8%', '0.61', '0.001'], ['422', '7.8%', '0.63', '0.355'], ['421', '4.4%', '0.67', '0.411']],
        lead: (i) => ['day 3', 'day 8', 'day 9', 'day 11', 'day 14'][i], rowTone: (i) => (i === 2 ? 'drop' : i === 3 ? 'hot' : '') }),
      col(codeBox(PY_LLM, 'python', 'llm_monitoring.py'), output(OUT_LLM, { title: 'Output', tone: (i) => (i === 2 ? 'drop' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Respond',
    title: 'Responding: retraining on late labels barely helped, a tighter cut-off did, and metrics go to dashboards',
    kind: 'Step',
    body: [
      'First <strong>triage</strong>: a data bug (fix and block), covariate drift (often watch) or concept drift (act). Here it was concept drift that kept getting worse every week.',
      'Retraining on labels available in week 12 (up to week 8) barely helped: bad among approved <strong>32.7% → 32.6%</strong>, because the drift outran the labels. Tightening the cut-off from 0.25 to <strong>0.210</strong> using the newest labelled weeks brought it to <strong>29.4%</strong>, at the cost of approvals (32.9% → 24.3%).',
      'Monitoring results become <strong>metrics</strong>: here prometheus_client gauges for PSI per feature and mean score, scraped into Prometheus and drawn in Grafana. Tools such as Evidently, WhyLabs or Arize do these checks for you.',
    ],
    example: { title: 'Response playbook', steps: [
      'Triage the alert type',
      'Guardrail: threshold, rules, manual review',
      'Retrain or recalibrate on recent data',
      'Roll back if a deploy caused it',
    ] },
    note: { title: 'Interview tip', text: 'Cover the four layers (service, data quality, drift, performance), PSI and its bands, why p-values mislead on big data, label lag and proxies, AUC vs calibration, covariate vs concept drift, alert fatigue with corrections and persistence, LLM signals, and a response playbook with retraining, guardrails and rollback.' },
    plain: [
      { term: 'guardrail', means: 'A safety rule around the model.', everyday: 'A speed limiter on a car.', ai: 'Tighter cut-off.' },
      { term: 'retrain', means: 'Fit the model on newer data.', everyday: 'Updating a map after new roads.', ai: 'Labels to week 8.' },
      { term: 'gauge', means: 'A metric that goes up and down.', everyday: 'A fuel gauge.', ai: 'model_feature_psi.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Old model bad rate', value: '32.7%' },
      { label: 'Retrained', value: '32.6%' },
      { label: 'Cut-off 0.210', value: '29.4%', hot: true },
      { label: 'Approval cost', value: '32.9% → 24.3%' },
    ],
    view: () => row(
      col(
        table({ title: 'weeks 11-12, bad among approved', cols: ['approval', 'bad approved'],
          rows: [['32.9%', '32.7%'], ['30.5%', '32.6%'], ['24.3%', '29.4%']],
          lead: (i) => ['old model, 0.25', 'retrained, 0.25', 'old model, 0.210'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Monitor in layers, judge drift by size not p-value, watch proxies while labels are late, check calibration and not only AUC, tell covariate from concept drift, alert on persistent changes, and have a playbook: guardrail first, then retrain or roll back.', 'hot'),
      ),
      col(codeBox(PY_RESPOND, 'python', 'respond.py'), output(OUT_RESPOND, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Model Monitoring',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 4, 6 and 7 come up most: why monitor, PSI, what to do while labels are late, and covariate vs concept drift. Expect a follow-up on why AUC can look fine while the business suffers.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe monitoring a live model: data checks that block bad batches, daily PSI per feature and on the score against the training window, business metrics such as approval rate on a dashboard, performance and calibration on rolling windows once labels arrive, sliced by segment, alerts with owners and runbooks, and for LLM features the prompt version, tokens, cost, refusals, feedback and a judged sample on every day of traffic.' },
    view: () => row(col(...MON_QA.slice(0, 5)), col(...MON_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is PSI by hand; 2 is false alarms; 3 is label lag; 4 is noise; 5 is LLM cost.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add monitoring to a model of yours: save its training data as the reference, write data checks for one new batch, compute PSI per feature and on the scores for a few later batches, plot calibration once you have labels, write one alert rule with a threshold and persistence, and export two metrics with prometheus_client.' },
    lines: part(11),
    view: () => row(
      col(...MON_PRACTICE_CARDS),
      col(
        codeBox(MON_PY_PRACTICE, 'python', 'practice.py'),
        output(MON_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
