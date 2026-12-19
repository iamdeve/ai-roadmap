// 18 · Recommendation Engine (project): "recommended for you" for an online
// shop. Implicit interactions with a long tail and a split by time, offline
// metrics (recall@10, NDCG@10, coverage) against random and popularity
// baselines, item-item collaborative filtering, implicit ALS tuned on a
// validation split, cold start with content features and onboarding, a
// two-stage pipeline with a gradient-boosted ranker, diversity re-ranking and
// business rules, a FastAPI endpoint with session signals, and an A/B test with
// guardrails. The shop data, click rates and guardrail values are simulated with
// fixed seeds; the models, metrics and API are real code. Labelled in the code.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SPEC = String.raw`# 1. The project: "recommended for you" for an online shop
SPEC = {
    'surfaces': 'home feed, "customers also bought" on product pages, emails',
    'signals': 'implicit: views, add-to-cart, purchases (no star ratings)',
    'offline metrics': 'recall@10, NDCG@10, coverage, diversity',
    'online metrics': 'click-through rate, add-to-cart rate, revenue per visit',
    'constraints': 'under 100 ms per request, new users and new products, no repeats of bought items',
}
for k, v in SPEC.items(): print('%-16s %s' % (k, v))
PIPELINE = ['collect interactions', 'candidate generation (fast, hundreds of items)', 'ranking (slower model, top 10)',
            're-ranking (diversity, business rules)', 'serve and log', 'A/B test and retrain']
for i, s in enumerate(PIPELINE, 1): print('%d. %s' % (i, s))
print('data here is a simulated shop (labelled): 600 users, 240 products, seeded; the models, metrics and API are real code')`;
const OUT_SPEC = String.raw`surfaces         home feed, "customers also bought" on product pages, emails
signals          implicit: views, add-to-cart, purchases (no star ratings)
offline metrics  recall@10, NDCG@10, coverage, diversity
online metrics   click-through rate, add-to-cart rate, revenue per visit
constraints      under 100 ms per request, new users and new products, no repeats of bought items
1. collect interactions
2. candidate generation (fast, hundreds of items)
3. ranking (slower model, top 10)
4. re-ranking (diversity, business rules)
5. serve and log
6. A/B test and retrain
data here is a simulated shop (labelled): 600 users, 240 products, seeded; the models, metrics and API are real code`;
const PY_DATA = String.raw`# 2. The data: implicit interactions, a long tail, and a split by time
import numpy as np, pandas as pd, math, time
rng = np.random.default_rng(7)
N_USERS, N_ITEMS, CATS = 600, 240, ['phones', 'laptops', 'audio', 'books', 'kitchen', 'fitness', 'toys', 'beauty']
items = pd.DataFrame({'item': range(N_ITEMS), 'cat': [CATS[i % 8] for i in range(N_ITEMS)],
                      'price': rng.choice([800, 2500, 6000, 15000, 60000], N_ITEMS),
                      'pop': rng.pareto(1.5, N_ITEMS) + 0.2})      # a few items are very popular
user_taste = rng.dirichlet(np.ones(8) * 0.3, N_USERS)                  # each user likes 1 to 3 categories
cat_idx = np.array([i % 8 for i in range(N_ITEMS)])
rows = []
for u in range(N_USERS):
    w = user_taste[u, cat_idx] * items['pop'].values; w = w / w.sum()
    n = int(rng.integers(8, 40))
    for t, it in enumerate(rng.choice(N_ITEMS, size=n, replace=False, p=w)):
        rows.append((u, int(it), t, rng.choice(['view', 'cart', 'purchase'], p=[0.7, 0.2, 0.1])))
ev = pd.DataFrame(rows, columns=['user', 'item', 't', 'event'])
ev['weight'] = ev['event'].map({'view': 1, 'cart': 3, 'purchase': 5})
print('%d interactions, %d users, %d items; matrix %.1f percent filled' % (len(ev), N_USERS, N_ITEMS, 100 * len(ev) / (N_USERS * N_ITEMS)))
counts = ev['item'].value_counts()
print('top 10 percent of items get %d percent of interactions (long tail)' % round(100 * counts.iloc[:N_ITEMS // 10].sum() / len(ev)))
print(ev['event'].value_counts().to_string())
# split by time: each user's last 20 percent of interactions is the test set (never a random split)
ev['rank'] = ev.groupby('user')['t'].rank(pct=True)
train, test = ev[ev['rank'] <= 0.8].copy(), ev[ev['rank'] > 0.8].copy()
print('train %d, test %d interactions; test users %d' % (len(train), len(test), test['user'].nunique()))`;
const OUT_DATA = String.raw`14224 interactions, 600 users, 240 items; matrix 9.9 percent filled
top 10 percent of items get 33 percent of interactions (long tail)
event
view        9965
cart        2838
purchase    1421
train 11132, test 3092 interactions; test users 600`;
const PY_BASE = String.raw`# 3. How to score a recommender offline, and the baseline to beat: most popular
from collections import defaultdict
seen = train.groupby('user')['item'].apply(set).to_dict()
truth = test.groupby('user')['item'].apply(set).to_dict()
def evaluate(recommend, k=10, users=None, truth=truth):
    users = users or sorted(truth)
    rec_sum = ndcg_sum = 0.0; shown = set()
    for u in users:
        recs = recommend(u, k)
        shown.update(recs)
        hits = [1 if r in truth[u] else 0 for r in recs]
        rec_sum += sum(hits) / len(truth[u])
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth[u]))))
        ndcg_sum += dcg / idcg
    return {'recall@10': rec_sum / len(users), 'ndcg@10': ndcg_sum / len(users), 'coverage': len(shown) / N_ITEMS}
def show(name, m): print('%-22s recall@10 %.3f  ndcg@10 %.3f  coverage %3d percent' % (name, m['recall@10'], m['ndcg@10'], round(100 * m['coverage'])))
RESULTS = {}
pop_rank = train.groupby('item')['weight'].sum().sort_values(ascending=False).index.tolist()
def rec_popular(u, k): return [i for i in pop_rank if i not in seen.get(u, ())][:k]
rng_r = np.random.default_rng(1)
def rec_random(u, k): return [int(i) for i in rng_r.permutation(N_ITEMS) if i not in seen.get(u, ())][:k]
RESULTS['random'] = evaluate(rec_random); show('random', RESULTS['random'])
RESULTS['most popular'] = evaluate(rec_popular); show('most popular', RESULTS['most popular'])
print('always remove items the user already has: they are not news')`;
const OUT_BASE = String.raw`random                 recall@10 0.049  ndcg@10 0.037  coverage 100 percent
most popular           recall@10 0.168  ndcg@10 0.132  coverage  11 percent
always remove items the user already has: they are not news`;
const PY_ITEMCF = String.raw`# 4. Item-to-item collaborative filtering: "customers who bought this also bought"
from scipy.sparse import csr_matrix
R = csr_matrix((train['weight'].astype(float), (train['user'], train['item'])), shape=(N_USERS, N_ITEMS))
Rb = (R > 0).astype(float)
norms = np.sqrt(np.asarray(Rb.multiply(Rb).sum(axis=0))).ravel() + 1e-9
S = (Rb.T @ Rb).toarray() / np.outer(norms, norms)        # cosine similarity between item columns
np.fill_diagonal(S, 0)
def similar_items(i, k=5): return [int(j) for j in np.argsort(-S[i])[:k]]
probe = int(pop_rank[3])
print('item %d (%s) -> also bought: %s' % (probe, items.cat[probe], [(j, items.cat[j]) for j in similar_items(probe, 4)]))
def rec_itemcf(u, k):
    scores = R[u].toarray().ravel() @ S                    # weighted sum of similarities to what the user touched
    scores[list(seen.get(u, ()))] = -np.inf
    return [int(i) for i in np.argsort(-scores)[:k]]
RESULTS['item-item CF'] = evaluate(rec_itemcf); show('item-item CF', RESULTS['item-item CF'])
same = np.mean([items.cat[j] == items.cat[probe] for j in similar_items(probe, 10)])
print('%d of 10 neighbours share the category, learned only from co-interactions' % round(10 * same))`;
const OUT_ITEMCF = String.raw`item 4 (kitchen) -> also bought: [(156, 'kitchen'), (172, 'kitchen'), (60, 'kitchen'), (180, 'kitchen')]
item-item CF           recall@10 0.312  ndcg@10 0.276  coverage  58 percent
8 of 10 neighbours share the category, learned only from co-interactions`;
const PY_ALS = String.raw`# 5. Matrix factorisation for implicit feedback (ALS), tuned on a validation split
def als_implicit(R, factors=24, reg=0.1, alpha=15, iters=8, seed=0):
    P = (R > 0).astype(float).toarray(); C = 1 + alpha * R.toarray()   # preference and confidence
    g = np.random.default_rng(seed)
    U = g.normal(0, 0.1, (R.shape[0], factors)); V = g.normal(0, 0.1, (R.shape[1], factors))
    I = reg * np.eye(factors)
    for _ in range(iters):
        for u in range(R.shape[0]):
            Cu = C[u]; U[u] = np.linalg.solve((V.T * Cu) @ V + I, (V.T * Cu) @ P[u])
        for i in range(R.shape[1]):
            Ci = C[:, i]; V[i] = np.linalg.solve((U.T * Ci) @ U + I, (U.T * Ci) @ P[:, i])
    return U, V
def make_rec(U, V, seen_map):
    def rec(u, k):
        s = U[u] @ V.T; s[list(seen_map.get(u, ()))] = -np.inf
        return [int(i) for i in np.argsort(-s)[:k]]
    return rec
# carve a validation set out of train (last 20 percent of each user's train history); the test set stays untouched
train['r2'] = train.groupby('user')['t'].rank(pct=True)
fit, valid = train[train['r2'] <= 0.8], train[train['r2'] > 0.8]
R_fit = csr_matrix((fit['weight'].astype(float), (fit['user'], fit['item'])), shape=(N_USERS, N_ITEMS))
seen_fit, truth_valid = fit.groupby('user')['item'].apply(set).to_dict(), valid.groupby('user')['item'].apply(set).to_dict()
best = None
for f, reg, a in [(24, 0.1, 15), (64, 0.1, 15), (8, 1, 10), (16, 10, 5)]:
    m = evaluate(make_rec(*als_implicit(R_fit, f, reg, a), seen_fit), truth=truth_valid)
    print('  factors %-3d reg %-4s alpha %-3d validation recall@10 %.3f' % (f, reg, a, m['recall@10']))
    if best is None or m['recall@10'] > best[0]: best = (m['recall@10'], f, reg, a)
_, ALS_F, ALS_REG, ALS_A = best
t0 = time.time(); U, V = als_implicit(R, ALS_F, ALS_REG, ALS_A)
print('chosen factors %d, reg %s, alpha %d; retrained on all train data in %.1f s' % (ALS_F, ALS_REG, ALS_A, time.time() - t0))
rec_als = make_rec(U, V, seen)
RESULTS['ALS'] = evaluate(rec_als); show('ALS (tuned)', RESULTS['ALS'])`;
const OUT_ALS = String.raw`  factors 24  reg 0.1  alpha 15  validation recall@10 0.228
  factors 64  reg 0.1  alpha 15  validation recall@10 0.148
  factors 8   reg 1    alpha 10  validation recall@10 0.298
  factors 16  reg 10   alpha 5   validation recall@10 0.307
chosen factors 16, reg 10, alpha 5; retrained on all train data in 0.2 s
ALS (tuned)            recall@10 0.314  ndcg@10 0.278  coverage  85 percent`;
const PY_COLD = String.raw`# 6. Cold start: new products and new users, where collaborative filtering has nothing to go on
from sklearn.preprocessing import OneHotEncoder
F = OneHotEncoder().fit_transform(items[['cat', 'price']].astype(str)).toarray()   # item features: category + price band
F = F / np.linalg.norm(F, axis=1, keepdims=True)
# a new product: audio, 2,500 rupees, zero interactions
new_f = OneHotEncoder(categories='auto').fit(items[['cat', 'price']].astype(str)).transform(pd.DataFrame({'cat': ['audio'], 'price': ['2500']})).toarray().ravel()
new_f = new_f / np.linalg.norm(new_f)
print('new item: no interactions, so item-item CF scores it 0 for everyone; its content matches other audio items at 2,500 rupees (similarity %.2f)' % (F @ new_f).max())
user_profile = (R @ F) / (np.asarray(R.sum(axis=1)) + 1e-9)          # each user's average taste in feature space
fits = user_profile @ new_f
print('content-based: show it to the %d users whose taste fits best (top 5 percent), e.g. users %s' % (N_USERS // 20, [int(x) for x in np.argsort(-fits)[:3]]))
# new users: pretend 100 users have only their first 3 interactions
cold = list(range(100))
first3 = train[train['user'].isin(cold)].sort_values('t').groupby('user').head(3)
seen3 = first3.groupby('user')['item'].apply(set).to_dict()
def rec_cf3(u, k):
    row = np.zeros(N_ITEMS); row[list(seen3[u])] = 1
    s = row @ S; s[list(seen3[u])] = -np.inf
    return [int(i) for i in np.argsort(-s)[:k]]
def rec_pop3(u, k): return [i for i in pop_rank if i not in seen3[u]][:k]
fav = {u: CATS[int(np.argmax(user_taste[u]))] for u in cold}        # simulated onboarding answer: "what do you shop for?"
def rec_onboard(u, k): return [i for i in pop_rank if items.cat[i] == fav[u] and i not in seen3[u]][:k]
tr_cold = {u: set(ev[(ev.user == u) & ~ev.item.isin(seen3[u])]['item']) for u in cold}
for name, f in [('popular', rec_pop3), ('item CF from 3 clicks', rec_cf3), ('onboarding category', rec_onboard)]:
    print('new users, %-22s recall@10 %.3f' % (name, evaluate(f, users=cold, truth=tr_cold)['recall@10']))`;
const OUT_COLD = String.raw`new item: no interactions, so item-item CF scores it 0 for everyone; its content matches other audio items at 2,500 rupees (similarity 1.00)
content-based: show it to the 30 users whose taste fits best (top 5 percent), e.g. users [141, 509, 555]
new users, popular                recall@10 0.199
new users, item CF from 3 clicks  recall@10 0.277
new users, onboarding category    recall@10 0.253`;
const PY_RANK = String.raw`# 7. Two stages: cheap candidate generation, then a learned ranker on richer features
from sklearn.ensemble import HistGradientBoostingClassifier
def candidates(u, Uu, Vm, Rm, Sm, seen_map, n=50):
    a = Uu[u] @ Vm.T; b = Rm[u].toarray().ravel() @ Sm
    for s_ in (a, b): s_[list(seen_map.get(u, ()))] = -np.inf
    return list(dict.fromkeys([int(i) for i in np.argsort(-a)[:n]] + [int(i) for i in np.argsort(-b)[:n]]))
pop_score = np.log1p(np.bincount(train['item'], weights=train['weight'], minlength=N_ITEMS))
def features(u, cands, Uu, Vm, Rm, Sm):
    row = Rm[u].toarray().ravel(); touched = row > 0
    cat_share = np.array([row[cat_idx == cat_idx[i]].sum() for i in cands]) / (row.sum() + 1e-9)
    price_fit = np.array([np.mean(items.price.values[touched] == items.price[i]) for i in cands])
    return np.column_stack([Uu[u] @ Vm[cands].T, row @ Sm[:, cands], pop_score[cands], cat_share, price_fit])
# training data comes from the validation period: models fitted on fit, labels from valid
Rb_fit = (R_fit > 0).astype(float); nf = np.sqrt(np.asarray(Rb_fit.sum(axis=0))).ravel() + 1e-9
S_fit = (Rb_fit.T @ Rb_fit).toarray() / np.outer(nf, nf); np.fill_diagonal(S_fit, 0)
U_fit, V_fit = als_implicit(R_fit, ALS_F, ALS_REG, ALS_A)
X, y = [], []
for u in range(N_USERS):
    c = candidates(u, U_fit, V_fit, R_fit, S_fit, seen_fit)
    X.append(features(u, c, U_fit, V_fit, R_fit, S_fit)); y += [int(i in truth_valid.get(u, ())) for i in c]
X = np.vstack(X); y = np.array(y)
ranker = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=0).fit(X, y)
print('ranker trained on %d candidate rows, %.1f percent positive, 5 features' % (len(y), 100 * y.mean()))
cand_cache = {u: candidates(u, U, V, R, S, seen) for u in range(N_USERS)}
cand_recall = np.mean([len(set(cand_cache[u]) & truth[u]) / len(truth[u]) for u in truth])
print('stage 1: about %d candidates per user hold %d percent of the test items' % (np.mean([len(c) for c in cand_cache.values()]), round(100 * cand_recall)))
def rec_two_stage(u, k):
    c = cand_cache[u]; p = ranker.predict_proba(features(u, c, U, V, R, S))[:, 1]
    return [c[j] for j in np.argsort(-p)[:k]]
RESULTS['two-stage'] = evaluate(rec_two_stage); show('two-stage + ranker', RESULTS['two-stage'])
for name in ['most popular', 'item-item CF', 'ALS']: show(name, RESULTS[name])`;
const OUT_RANK = String.raw`ranker trained on 41137 candidate rows, 4.6 percent positive, 5 features
stage 1: about 68 candidates per user hold 80 percent of the test items
two-stage + ranker     recall@10 0.341  ndcg@10 0.299  coverage  82 percent
most popular           recall@10 0.168  ndcg@10 0.132  coverage  11 percent
item-item CF           recall@10 0.312  ndcg@10 0.276  coverage  58 percent
ALS                    recall@10 0.314  ndcg@10 0.278  coverage  85 percent`;
const PY_DIVERSE = String.raw`# 8. Beyond accuracy: diversity, popularity bias and business rules in a re-ranking step
def ild(recs): return np.mean([cat_idx[a] != cat_idx[b] for x, a in enumerate(recs) for b in recs[x + 1:]])  # share of pairs from different categories
def mmr(u, k, lam):
    c = cand_cache[u]; rel = ranker.predict_proba(features(u, c, U, V, R, S))[:, 1]
    chosen = []
    while len(chosen) < k:
        best_j, best_v = None, -1e9
        for j in range(len(c)):
            if j in chosen: continue
            red = max((S[c[j], c[x]] for x in chosen), default=0)          # similarity to what is already picked
            v = lam * rel[j] - (1 - lam) * red * rel.max()
            if v > best_v: best_j, best_v = j, v
        chosen.append(best_j)
    return [c[j] for j in chosen]
sample = sorted(truth)[:300]
for lam in (1.0, 0.7, 0.4):
    rec = lambda u, k, lam=lam: mmr(u, k, lam)
    m = evaluate(rec, users=sample)
    lists = [rec(u, 10) for u in sample[:100]]
    print('lambda %.1f  recall@10 %.3f  diversity %.2f  avg popularity rank %3d' % (lam, m['recall@10'], np.mean([ild(l) for l in lists]),
          np.mean([pop_rank.index(i) for l in lists for i in l])))
# business rules applied last: drop out-of-stock items, at most 3 per category
out_of_stock = set(pop_rank[:5])
def apply_rules(recs, k=10, per_cat=3):
    out, n = [], defaultdict(int)
    for i in recs:
        if i in out_of_stock or n[cat_idx[i]] >= per_cat: continue
        out.append(i); n[cat_idx[i]] += 1
        if len(out) == k: break
    return out
u = sample[0]; raw = mmr(u, 30, 1.0)
print('user %d: top 10 before rules %s' % (u, [items.cat[i] for i in raw[:10]]))
print('user %d: after rules        %s' % (u, [items.cat[i] for i in apply_rules(raw)]))`;
const OUT_DIVERSE = String.raw`lambda 1.0  recall@10 0.338  diversity 0.60  avg popularity rank  43
lambda 0.7  recall@10 0.348  diversity 0.60  avg popularity rank  46
lambda 0.4  recall@10 0.297  diversity 0.67  avg popularity rank  67
user 0: top 10 before rules ['fitness', 'fitness', 'phones', 'phones', 'fitness', 'fitness', 'fitness', 'toys', 'toys', 'fitness']
user 0: after rules        ['fitness', 'fitness', 'phones', 'phones', 'fitness', 'toys', 'toys', 'toys', 'phones', 'books']`;
const PY_SERVE = String.raw`# 9. Serving: precompute what you can, answer in milliseconds, react to the current session
from fastapi import FastAPI
from fastapi.testclient import TestClient
api = FastAPI()
CACHE = {}
@api.get('/recommend')
def recommend(user: int, k: int = 10, session: str = ''):
    recent = [int(x) for x in session.split(',') if x]
    key = (user, tuple(recent))
    if key in CACHE: return {'items': CACHE[key], 'cached': True}
    c = list(cand_cache[user])
    if recent:   # items similar to what they are looking at right now join the candidates
        c = list(dict.fromkeys(c + [int(j) for j in np.argsort(-S[recent].sum(axis=0))[:30]]))
        c = [i for i in c if i not in recent]
    X_ = features(user, c, U, V, R, S)
    p = ranker.predict_proba(X_)[:, 1] + (0.5 * S[recent][:, c].max(axis=0) if recent else 0)
    out = apply_rules([c[j] for j in np.argsort(-p)])[:k]
    CACHE[key] = out
    return {'items': out, 'cached': False}
client = TestClient(api)
lat = []
for u in range(200):
    t0 = time.perf_counter(); r = client.get('/recommend', params={'user': u}); lat.append(1000 * (time.perf_counter() - t0))
print('200 requests: p50 %.0f ms, p95 %.0f ms (in-process; budget 100 ms)' % (np.percentile(lat, 50), np.percentile(lat, 95)))
t0 = time.perf_counter(); r = client.get('/recommend', params={'user': 0}); print('repeat request: cached=%s in %.1f ms' % (r.json()['cached'], 1000 * (time.perf_counter() - t0)))
before = client.get('/recommend', params={'user': 7}).json()['items']
kitchen = [int(i) for i in pop_rank if items.cat[i] == 'kitchen'][:2]
after = client.get('/recommend', params={'user': 7, 'session': ','.join(map(str, kitchen))}).json()['items']
print('user 7 home feed:          %s' % sorted(set(items.cat[i] for i in before)))
print('after viewing 2 kitchen items: %d of 10 are kitchen (was %d)' % (sum(items.cat[i] == 'kitchen' for i in after), sum(items.cat[i] == 'kitchen' for i in before)))
print('at scale: item vectors go in an approximate nearest-neighbour index; features come from a feature store')`;
const OUT_SERVE = String.raw`200 requests: p50 17 ms, p95 19 ms (in-process; budget 100 ms)
repeat request: cached=True in 4.9 ms
user 7 home feed:          ['beauty', 'books', 'laptops', 'phones']
after viewing 2 kitchen items: 3 of 10 are kitchen (was 0)
at scale: item vectors go in an approximate nearest-neighbour index; features come from a feature store`;
const PY_SHIP = String.raw`# 10. Proving it online: an A/B test with a guardrail, then the story
g = np.random.default_rng(42)
visits = 20000
ctr_true = {'control: most popular': 0.031, 'treatment: two-stage': 0.036}     # simulated true click rates (labelled)
clicks = {arm: int(g.binomial(visits, p)) for arm, p in ctr_true.items()}
(c_name, c_k), (t_name, t_k) = clicks.items()
p1, p2 = c_k / visits, t_k / visits; pooled = (c_k + t_k) / (2 * visits)
z = (p2 - p1) / math.sqrt(pooled * (1 - pooled) * 2 / visits)
p_value = math.erfc(abs(z) / math.sqrt(2))
se = math.sqrt(p1 * (1 - p1) / visits + p2 * (1 - p2) / visits)
for name, k in clicks.items(): print('%-24s %d visits, %d clicks, CTR %.2f percent' % (name, visits, k, 100 * k / visits))
print('lift %+.2f points (%+.0f percent relative), 95 percent CI %+.2f to %+.2f points, z %.2f, p %.4f' % (100 * (p2 - p1), 100 * (p2 / p1 - 1), 100 * (p2 - p1 - 1.96 * se), 100 * (p2 - p1 + 1.96 * se), z, p_value))
# how many visits per arm to detect 0.3 points on a 3.1 percent base with 80 percent power?
n_needed = (1.96 + 0.84) ** 2 * 2 * 0.031 * 0.969 / 0.003 ** 2
print('visits per arm to detect +0.3 points: about %d' % round(n_needed, -3))
guard = {'p95 latency ms': (19, 20, 100), 'returns rate percent': (4.1, 4.2, 5.0)}   # control, treatment, limit (simulated)
for k_, (cv, tv, lim) in guard.items(): print('guardrail %-20s control %s treatment %s limit %s -> %s' % (k_, cv, tv, lim, 'OK' if tv <= lim else 'STOP'))
print('decision: ship the two-stage model; log impressions and clicks, retrain weekly, keep a 5 percent random holdout')`;
const OUT_SHIP = String.raw`control: most popular    20000 visits, 599 clicks, CTR 3.00 percent
treatment: two-stage     20000 visits, 734 clicks, CTR 3.67 percent
lift +0.68 points (+23 percent relative), 95 percent CI +0.32 to +1.03 points, z 3.76, p 0.0002
visits per arm to detect +0.3 points: about 52000
guardrail p95 latency ms       control 19 treatment 20 limit 100 -> OK
guardrail returns rate percent control 4.1 treatment 4.2 limit 5.0 -> OK
decision: ship the two-stage model; log impressions and clicks, retrain weekly, keep a 5 percent random holdout`;
const RECO_PY_PRACTICE = String.raw`import math
# P1 a user's 3 test items; the top-10 list hits them at positions 1 and 4. Recall@10 and NDCG@10
dcg = 1 / math.log2(2) + 1 / math.log2(5); idcg = sum(1 / math.log2(i + 2) for i in range(3))
print('P1 recall@10 %.2f, NDCG@10 %.2f' % (2 / 3, dcg / idcg))
# P2 cosine similarity of two items bought by user sets of size 40 and 10, with 8 users in common (binary vectors)
print('P2 cosine %.2f' % (8 / math.sqrt(40 * 10)))
# P3 ALS with 1,000,000 users, 200,000 items, 64 factors, float32: memory for the two factor tables
print('P3 %.0f MB' % ((1000000 + 200000) * 64 * 4 / 1e6))
# P4 an A/B test: 3.0 percent CTR in control; detect +0.3 points with 95 percent confidence and 80 percent power. Visits per arm
print('P4 about %d visits per arm' % round((1.96 + 0.84) ** 2 * 2 * 0.03 * 0.97 / 0.003 ** 2, -3))
# P5 scoring all 50,000 items with a ranker takes 2 microseconds each; a 300-item candidate stage instead. Time per request
print('P5 all items %.0f ms vs candidates %.1f ms' % (50000 * 2e-3, 300 * 2e-3))`;
const RECO_OUT_PRACTICE = String.raw`P1 recall@10 0.67, NDCG@10 0.67
P2 cosine 0.40
P3 307 MB
P4 about 51000 visits per arm
P5 all items 100 ms vs candidates 0.6 ms`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['requirements and pipeline', PY_SPEC],
  ['data and time split', PY_DATA],
  ['evaluation and baselines', PY_BASE],
  ['item-item collaborative filtering', PY_ITEMCF],
  ['matrix factorisation', PY_ALS],
  ['cold start', PY_COLD],
  ['two-stage ranking', PY_RANK],
  ['re-ranking and rules', PY_DIVERSE],
  ['serving', PY_SERVE],
  ['A/B test', PY_SHIP],
  ['practice: solutions', RECO_PY_PRACTICE],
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

const RECO_QA = [
  card('1. Describe the architecture of a recommendation system.', 'Log interactions, generate a few hundred candidates per user with cheap models (collaborative filtering, embeddings, popularity), rank them with a learned model on richer features, re-rank for diversity and business rules, serve within a latency budget, and prove it with an A/B test before retraining on new logs (step 1).'),
  card('2. Implicit versus explicit feedback: why does it matter?', 'Most shops have views, carts and purchases, not star ratings (step 2). A missing interaction does not mean dislike, so models treat implicit data as preference with a confidence weight (here view 1, cart 3, purchase 5) instead of predicting a rating. The data is also sparse (9.9 percent filled here) and long-tailed.'),
  card('3. How do you evaluate a recommender offline?', 'Split by time, never randomly, so you predict the future from the past; remove items the user already has; and score top-k lists with recall@k, NDCG@k and coverage (steps 2 and 3). Always compare to baselines: random scored 0.049 recall@10 and most popular 0.168.'),
  card('4. Explain item-item collaborative filtering.', 'Represent each item by the users who interacted with it and compare items with cosine similarity; recommend items similar to what the user touched (step 4). It reached 0.312 recall@10, and 8 of 10 neighbours of a kitchen item were kitchen items, learned only from co-interactions. It powers “customers who bought this also bought”.'),
  card('5. What is matrix factorisation, and how do you tune it?', 'Learn a vector per user and per item so their dot product predicts preference; ALS alternates closed-form solves for users and items, with confidence weights for implicit data (step 5). Tune factors and regularisation on a validation split carved from training data, never on the test set: 64 factors overfit (0.148), 16 with strong regularisation won (0.314 on test).'),
  card('6. How do you handle cold start?', 'New items have no interactions, so use content features (category, price, text) to match them to users whose taste fits; new users get popular items, items similar to their first clicks, or picks from an onboarding question (step 6). With 3 clicks, item CF reached 0.277 recall@10 versus 0.199 for popular.'),
  card('7. Why two stages, candidate generation and ranking?', 'Scoring every item with a rich model is too slow, so cheap models pick a few hundred candidates and a learned ranker orders them using many features (step 7). About 68 candidates held 80 percent of test items, and the gradient-boosted ranker lifted recall@10 to 0.341 from 0.314. Train the ranker on a period before the test period.'),
  card('8. Is accuracy enough? What else do you optimise?', 'No: also diversity, coverage, popularity bias and business rules (step 8). MMR re-ranking traded a little relevance for variety: lambda 0.7 kept recall at 0.348 while lambda 0.4 raised diversity to 0.67 but cut recall to 0.297. Rules removed out-of-stock items and capped each category at 3.'),
  card('9. How do you serve recommendations within 100 ms?', 'Precompute candidates and embeddings, keep features in a store, use approximate nearest-neighbour search, cache results, and add session signals at request time (step 9). The API answered in about 17 ms at p50; after viewing 2 kitchen items, 3 of 10 results became kitchen items (the per-category cap).'),
  card('10. How do you prove a new recommender works?', 'An A/B test on a primary metric such as click-through rate, sized in advance, with guardrails like latency and returns (step 10). In the simulated test CTR rose from 3.00 to 3.67 percent, CI +0.32 to +1.03 points, p 0.0002. Then log impressions, retrain regularly and keep a small random holdout to limit feedback loops.'),
];

const RECO_PRACTICE_CARDS = [
  card('P1. Recall and NDCG', 'A user has 3 test items; the top-10 list hits them at positions 1 and 4. What are recall@10 and NDCG@10?'),
  card('P2. Cosine similarity', 'Two items were bought by 40 and 10 users, with 8 users in common (binary vectors). Cosine similarity?'),
  card('P3. Factor memory', 'ALS with 1,000,000 users, 200,000 items, 64 factors in float32. How much memory for the two factor tables?'),
  card('P4. A/B test size', 'Control CTR is 3.0 percent. To detect +0.3 points with 95 percent confidence and 80 percent power, how many visits per arm?'),
  card('P5. Why candidates', 'A ranker takes 2 microseconds per item. Time per request when scoring all 50,000 items versus 300 candidates?'),
  card('Say it out loud', 'In one minute: “Design the recommendations on our shop’s home page, including new users and new products. How would you know it works?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '18-recommendation-engine',
  code,
  factsTitle: 'Recommendation Engine (project)',
  factsFoot: 'A recommender turns interaction logs into ranked lists. Split by time, beat random and popularity baselines on recall@k and NDCG@k, generate candidates with collaborative filtering and matrix factorisation, handle cold start with content and onboarding, rank candidates with a learned model, re-rank for diversity and business rules, serve in milliseconds, and prove the gain with an A/B test.',
  steps: [
  {
    label: 'Spec',
    title: 'The project: “recommended for you” for an online shop',
    kind: 'Concept',
    body: [
      'Recommendations drive a large share of what people watch and buy on Netflix, YouTube, Amazon and Daraz. This project builds them for an online shop: a <strong>home feed</strong>, “customers also bought” on product pages, and picks for emails.',
      'The signals are <strong>implicit</strong>: views, add-to-cart and purchases, with no star ratings. Offline the system is scored on recall@10, NDCG@10, coverage and diversity; online on click-through rate, add-to-cart rate and revenue per visit.',
      'Constraints: answers under 100 ms, sensible results for <strong>new users and new products</strong>, and no repeats of things already bought. The pipeline: collect interactions, generate candidates, rank, re-rank, serve and log, then A/B test and retrain. The shop data is simulated with fixed seeds; the models, metrics and API are real.',
    ],
    example: { title: 'The pipeline', steps: [
      'Collect interactions',
      'Candidates: hundreds of items, fast',
      'Ranking: a model picks the top 10',
      'Re-rank, serve, A/B test, retrain',
    ] },
    note: { title: 'In practice', text: 'Start with the simplest thing that beats popularity, measure it, and add stages only when they pay for themselves. Many shops get most of the value from item-to-item similarity alone.' },
    plain: [
      { term: 'recommender', means: 'System that ranks items for a user.', everyday: 'A shopkeeper who knows your taste.', ai: 'Ranked list.' },
      { term: 'implicit feedback', means: 'Behaviour such as views and purchases.', everyday: 'What you pick up, not what you say.', ai: 'No ratings.' },
      { term: 'candidate generation', means: 'Cheap first pass to shortlist items.', everyday: 'Pulling likely books off the shelf.', ai: 'Stage 1.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Users, products', value: '600, 240 (simulated)' },
      { label: 'Signals', value: 'views, carts, purchases' },
      { label: 'Latency budget', value: '100 ms', hot: true },
      { label: 'Stages', value: 'candidates, rank, re-rank' },
    ],
    view: () => row(
      table({ title: 'requirements', cols: ['target'],
        rows: [['home feed, also bought, emails'], ['views, carts, purchases'], ['recall@10, NDCG@10, coverage'], ['CTR, add-to-cart, revenue'], ['100 ms, cold start, no repeats']],
        lead: (i) => ['surfaces', 'signals', 'offline', 'online', 'constraints'][i], rowTone: (i) => (i === 4 ? 'hot' : '') }),
      col(codeBox(PY_SPEC, 'python', 'reco_spec.py'), output(OUT_SPEC, { title: 'Output', tone: (i) => (i === 6 ? 'hot' : i === 11 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Data',
    title: 'The data: sparse interactions, a long tail, and a split by time',
    kind: 'Step',
    body: [
      'The simulated shop has 600 users and 240 products in 8 categories. Each user likes 1 to 3 categories, and a few products are far more popular than others. That gives <strong>14,224 interactions</strong>, filling only 9.9 percent of the user-item matrix.',
      'There is a <strong>long tail</strong>: the top 10 percent of products get 33 percent of interactions. Events carry weights by strength of intent: view 1, cart 3, purchase 5. Real shops are far sparser, often well under 1 percent filled.',
      'The test set is each user’s <strong>last 20 percent</strong> of interactions in time: 11,132 for training and 3,092 for testing. A random split would let the model learn from the future and report scores it can never reach in production.',
    ],
    example: { title: 'Preparing the data', steps: [
      'Collect events with user, item, time',
      'Weight them by intent',
      'Check sparsity and the long tail',
      'Split by time per user',
    ] },
    note: { title: 'In practice', text: 'Log impressions too (what was shown, not only what was clicked). Without them you cannot tell “not interested” from “never saw it”, and you cannot correct for position bias later.' },
    plain: [
      { term: 'sparsity', means: 'Most user-item pairs have no data.', everyday: 'A mostly empty attendance sheet.', ai: '9.9 percent filled.' },
      { term: 'long tail', means: 'Few items get most attention.', everyday: 'Bestsellers vs the back shelves.', ai: 'Top 10 percent, 33 percent.' },
      { term: 'time split', means: 'Train on the past, test on the future.', everyday: 'Predicting next week, not last week.', ai: 'Last 20 percent.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Interactions', value: '14,224' },
      { label: 'Matrix filled', value: '9.9 percent' },
      { label: 'Top 10 percent of items', value: '33 percent of events', hot: true },
      { label: 'Train / test', value: '11,132 / 3,092' },
    ],
    view: () => row(
      table({ title: 'events', cols: ['count', 'weight'],
        rows: [['9,965', '1'], ['2,838', '3'], ['1,421', '5']],
        lead: (i) => ['view', 'cart', 'purchase'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_DATA, 'python', 'data.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Baselines',
    title: 'Score it offline, and beat random and most-popular first',
    kind: 'Step',
    body: [
      'Offline metrics score a <strong>top-10 list</strong> against what each user did later. <strong>Recall@10</strong> is the share of their test items that appear in the list; <strong>NDCG@10</strong> also rewards hits near the top; coverage is the share of the catalogue that appears in anyone’s list.',
      'Two baselines set the bar. Random scores 0.049 recall@10 with 100 percent coverage. <strong>Most popular</strong> scores 0.168, more than three times better, but shows only 11 percent of the catalogue: everyone sees the same few items.',
      'Every recommender removes items the user already has, because they are not news. Any model that cannot beat most-popular is not worth its complexity; it is a surprisingly strong baseline.',
    ],
    example: { title: 'One user’s score', steps: [
      'Recommend 10 items not yet seen',
      'Count hits against their future items',
      'Recall: hits over their test items',
      'NDCG: hits weighted by position',
    ] },
    note: { title: 'In practice', text: 'Offline metrics only rank ideas; they do not predict online gains well. Use them to decide what to A/B test, not what to ship.' },
    plain: [
      { term: 'recall@k', means: 'Share of relevant items found in the top k.', everyday: 'How many of your errands the list covered.', ai: '0.168 popular.' },
      { term: 'NDCG@k', means: 'Ranking score that favours early hits.', everyday: 'Best answers first gets more credit.', ai: '0.132 popular.' },
      { term: 'coverage', means: 'Share of items ever recommended.', everyday: 'How much of the shop gets shelf space.', ai: '11 percent popular.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Random recall@10', value: '0.049' },
      { label: 'Popular recall@10', value: '0.168', hot: true },
      { label: 'Popular coverage', value: '11 percent' },
      { label: 'Already owned', value: 'always removed' },
    ],
    view: () => row(
      table({ title: 'baselines', cols: ['recall@10', 'NDCG@10', 'coverage'],
        rows: [['0.049', '0.037', '100%'], ['0.168', '0.132', '11%']],
        lead: (i) => ['random', 'most popular'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_BASE, 'python', 'evaluate.py'), output(OUT_BASE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Item-item CF',
    title: 'Collaborative filtering: “customers who bought this also bought”',
    kind: 'Step',
    body: [
      'Item-item <strong>collaborative filtering</strong> describes each product by the users who interacted with it, and compares products with <strong>cosine similarity</strong>. Two products are similar when the same people touch both, whatever they are.',
      'Neighbours of a popular kitchen item were all kitchen items: 8 of 10 shared the category, though the model never saw categories. To recommend for a user, add up the similarities to everything they touched, weighted by event strength.',
      'It reached <strong>0.312 recall@10</strong>, almost double most-popular, and 58 percent coverage. Similarities can be precomputed nightly, which makes it fast to serve and easy to explain.',
    ],
    example: { title: 'Item-item CF', steps: [
      'Build the user-item matrix',
      'Cosine similarity between item columns',
      'Score items by similarity to the user’s history',
      'Remove owned items, take the top 10',
    ] },
    note: { title: 'In practice', text: 'Amazon’s early “customers who bought” feature was item-to-item collaborative filtering. It is still a strong, cheap candidate source and a good first model to ship.' },
    plain: [
      { term: 'collaborative filtering', means: 'Recommending from other users’ behaviour.', everyday: 'People like you also bought.', ai: 'No item features.' },
      { term: 'cosine similarity', means: 'Angle between two vectors.', everyday: 'How alike two shopping baskets are.', ai: 'Item columns.' },
      { term: 'co-interaction', means: 'Same user touched both items.', everyday: 'Bought together.', ai: 'The signal.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Recall@10', value: '0.312', hot: true },
      { label: 'NDCG@10', value: '0.276' },
      { label: 'Same-category neighbours', value: '8 of 10' },
      { label: 'Coverage', value: '58 percent' },
    ],
    view: () => row(
      table({ title: 'so far', cols: ['recall@10'],
        rows: [['0.049'], ['0.168'], ['0.312']],
        lead: (i) => ['random', 'most popular', 'item-item CF'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_ITEMCF, 'python', 'item_cf.py'), output(OUT_ITEMCF, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Matrix factorisation',
    title: 'Matrix factorisation (ALS): users and items as vectors, tuned honestly',
    kind: 'Step',
    body: [
      '<strong>Matrix factorisation</strong> learns a short vector for every user and every item so that their dot product predicts preference. For implicit data, <strong>ALS</strong> (alternating least squares) treats any interaction as “likes” with a confidence that grows with event weight, and solves for users and items in turn.',
      'Settings matter. Tuning on a <strong>validation split</strong> carved from training data (never the test set): 24 factors with weak regularisation scored 0.228, 64 factors overfit to 0.148, and 16 factors with strong regularisation won with 0.307.',
      'Retrained on all training data, tuned ALS scored <strong>0.314 recall@10</strong> with 85 percent coverage. It matches item CF on recall but covers more of the catalogue, and its vectors are reused for search and candidate generation.',
    ],
    example: { title: 'Tuning without cheating', steps: [
      'Split train into fit and validation',
      'Try a few settings on validation',
      'Retrain the best on all train data',
      'Score once on the test set',
    ] },
    note: { title: 'In practice', text: 'Libraries such as implicit, LightFM and Spark MLlib provide fast ALS. Deep learning versions (two-tower models) do the same job with features added, and are common at large scale.' },
    plain: [
      { term: 'latent factors', means: 'Hidden dimensions of taste.', everyday: 'Sliders like budget vs premium.', ai: '16 here.' },
      { term: 'ALS', means: 'Solve users, then items, then repeat.', everyday: 'Tightening one bolt at a time.', ai: 'Implicit ALS.' },
      { term: 'regularisation', means: 'Penalty that keeps vectors small.', everyday: 'Not trusting one loud opinion.', ai: 'reg 10.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Best setting', value: '16 factors, reg 10' },
      { label: '64 factors', value: 'overfit (0.148)' },
      { label: 'Test recall@10', value: '0.314', hot: true },
      { label: 'Coverage', value: '85 percent' },
    ],
    view: () => row(
      table({ title: 'validation recall@10', cols: ['score'],
        rows: [['0.228'], ['0.148'], ['0.298'], ['0.307']],
        lead: (i) => ['24 factors, reg 0.1', '64 factors, reg 0.1', '8 factors, reg 1', '16 factors, reg 10'][i], rowTone: (i) => (i === 3 ? 'keep' : i === 1 ? 'drop' : '') }),
      col(codeBox(PY_ALS, 'python', 'als.py'), output(OUT_ALS, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Cold start',
    title: 'Cold start: new products and new users',
    kind: 'Step',
    body: [
      'A <strong>new product</strong> has no interactions, so collaborative filtering scores it zero for everyone. Content features (category and price here; text and images in real shops) still describe it, so it can be shown to the 30 users whose average taste fits it best.',
      'A <strong>new user</strong> has little history. For 100 users who had made only 3 clicks: popular items scored 0.199 recall@10, items similar to those 3 clicks 0.277, and popular items in the category picked at an <strong>onboarding</strong> question 0.253.',
      'So a few clicks beat a sign-up question here, and both beat popularity. Production systems blend them: onboarding at first, then switch to behaviour as it arrives, with exploration slots so new products get a chance to collect data.',
    ],
    example: { title: 'Cold-start playbook', steps: [
      'New item: match by content features',
      'New user: popular, or ask one question',
      'After a few clicks: item similarity',
      'Reserve slots to explore new items',
    ] },
    note: { title: 'In practice', text: 'Hybrid models such as LightFM or two-tower networks add item and user features to collaborative filtering, so the same model handles warm and cold cases.' },
    plain: [
      { term: 'cold start', means: 'No history for a new user or item.', everyday: 'A new customer walks in.', ai: 'CF scores 0.' },
      { term: 'content-based', means: 'Recommend by item attributes.', everyday: 'More books by the same author.', ai: 'Category, price.' },
      { term: 'exploration', means: 'Showing uncertain items to learn.', everyday: 'A free sample at the counter.', ai: 'Bandits.' },
    ],
    lines: part(6),
    facts: [
      { label: 'New item, CF score', value: '0 for everyone' },
      { label: 'Popular (3 clicks)', value: '0.199' },
      { label: 'Item CF (3 clicks)', value: '0.277', hot: true },
      { label: 'Onboarding category', value: '0.253' },
    ],
    view: () => row(
      table({ title: 'new users, recall@10', cols: ['score'],
        rows: [['0.199'], ['0.277'], ['0.253']],
        lead: (i) => ['popular', 'item CF from 3 clicks', 'onboarding category'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_COLD, 'python', 'cold_start.py'), output(OUT_COLD, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Two stages',
    title: 'Two stages: cheap candidates, then a learned ranker',
    kind: 'Step',
    body: [
      'Stage 1, <strong>candidate generation</strong>, merges the top 50 from ALS and the top 50 from item CF: about 68 items per user that hold 80 percent of the test items. Anything missed here can never be recommended, so candidate recall matters.',
      'Stage 2, a <strong>ranker</strong>, is a gradient-boosted classifier on 5 features: ALS score, item-CF score, popularity, the user’s share of interactions in the item’s category, and price fit. It is trained on the validation period (41,137 rows, 4.6 percent positive) with models fitted only on data before it.',
      'The two-stage system scored <strong>0.341 recall@10</strong> and 0.299 NDCG@10, beating each model alone. Rankers at scale use hundreds of features (recency, price changes, time of day) and are often trained to predict clicks or purchases directly.',
    ],
    example: { title: 'Training the ranker', steps: [
      'Fit candidate models on the earlier period',
      'Make candidates for each user',
      'Label: did they interact later?',
      'Train on features, rank by probability',
    ] },
    note: { title: 'In practice', text: 'Keep training and serving features identical; a feature computed differently online is the most common reason a ranker that won offline loses online (training-serving skew).' },
    plain: [
      { term: 'ranker', means: 'Model that orders candidates.', everyday: 'The judge after the shortlist.', ai: 'Gradient boosting.' },
      { term: 'candidate recall', means: 'Share of good items in the shortlist.', everyday: 'Did the right books reach the desk?', ai: '80 percent.' },
      { term: 'training-serving skew', means: 'Features differ between training and live.', everyday: 'Practising on a different pitch.', ai: 'Silent loss.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Candidates per user', value: 'about 68' },
      { label: 'Candidate recall', value: '80 percent' },
      { label: 'Two-stage recall@10', value: '0.341', hot: true },
      { label: 'Ranker features', value: '5' },
    ],
    view: () => row(
      table({ title: 'test set', cols: ['recall@10', 'NDCG@10'],
        rows: [['0.168', '0.132'], ['0.312', '0.276'], ['0.314', '0.278'], ['0.341', '0.299']],
        lead: (i) => ['most popular', 'item-item CF', 'ALS', 'two-stage + ranker'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_RANK, 'python', 'two_stage.py'), output(OUT_RANK, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Re-ranking',
    title: 'Beyond accuracy: diversity, popularity bias and business rules',
    kind: 'Step',
    body: [
      'A list of ten nearly identical items is accurate and boring. <strong>MMR</strong> (maximal marginal relevance) picks items one at a time, trading relevance against similarity to items already picked, controlled by lambda.',
      'On 300 users: lambda 1.0 (no diversity) gave 0.338 recall@10 and 0.60 diversity; lambda 0.7 kept recall at 0.348; lambda 0.4 raised diversity to 0.67 and pushed less popular items, but cut recall to <strong>0.297</strong>. A little diversity was free here; too much cost relevance.',
      '<strong>Business rules</strong> run last: drop out-of-stock items, cap each category at 3, and add rules such as margins or sponsored slots. For user 0 the cap turned a fitness-heavy list into fitness, phones, toys and books.',
    ],
    example: { title: 'Re-ranking order', steps: [
      'Rank by relevance',
      'Re-rank with MMR for variety',
      'Apply stock and category rules',
      'Log what was finally shown',
    ] },
    note: { title: 'In practice', text: 'Popularity bias feeds itself: popular items get shown, clicked and shown again. Diversity, exploration slots and a small random holdout keep the catalogue and your data healthy.' },
    plain: [
      { term: 'MMR', means: 'Relevance minus similarity to picked items.', everyday: 'Not ordering the same dish twice.', ai: 'lambda.' },
      { term: 'diversity', means: 'How different the items in a list are.', everyday: 'A mixed fruit basket.', ai: '0.60 to 0.67.' },
      { term: 'popularity bias', means: 'Over-recommending popular items.', everyday: 'The rich get richer.', ai: 'Avg rank 43 to 67.' },
    ],
    lines: part(8),
    facts: [
      { label: 'lambda 1.0', value: '0.338 recall, 0.60 diversity' },
      { label: 'lambda 0.7', value: '0.348 recall', hot: true },
      { label: 'lambda 0.4', value: '0.297 recall, 0.67 diversity' },
      { label: 'Category cap', value: '3 per list' },
    ],
    view: () => row(
      table({ title: 'MMR trade-off', cols: ['recall@10', 'diversity'],
        rows: [['0.338', '0.60'], ['0.348', '0.60'], ['0.297', '0.67']],
        lead: (i) => ['lambda 1.0', 'lambda 0.7', 'lambda 0.4'][i], rowTone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') }),
      col(codeBox(PY_DIVERSE, 'python', 'rerank.py'), output(OUT_DIVERSE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Serving',
    title: 'Serving: precompute, cache, and react to the current session',
    kind: 'Step',
    body: [
      'The FastAPI endpoint GET /recommend takes a user and, optionally, the items in the current <strong>session</strong>. Candidates are precomputed; at request time it computes features, runs the ranker, applies the rules and caches the result.',
      'In-process, 200 requests took about <strong>17 ms at p50</strong> and 19 ms at p95, well inside the 100 ms budget; a repeated request came from the cache. Real deployments add network, feature lookups and many more items, which is why the budget is set early.',
      'Session signals make the feed react: after user 7 viewed 2 kitchen items, 3 of 10 results were kitchen items, up from 0 (the cap of 3 per category held). At scale, item vectors go in an approximate nearest-neighbour index (13 Vector Databases) and features in a feature store.',
    ],
    example: { title: 'One request', steps: [
      'Look up precomputed candidates',
      'Add items similar to the session',
      'Compute features, run the ranker',
      'Apply rules, cache, log impressions',
    ] },
    note: { title: 'In practice', text: 'Split work by freshness: retrain models daily or weekly, refresh candidates hourly, and compute session features per request. Log every impression with its position for the next training run.' },
    plain: [
      { term: 'p95 latency', means: '95 percent of requests are faster.', everyday: 'Almost every customer’s wait.', ai: '19 ms.' },
      { term: 'session signal', means: 'What the user is doing right now.', everyday: 'The aisle they are standing in.', ai: 'Kitchen views.' },
      { term: 'feature store', means: 'Shared store of model features.', everyday: 'A labelled pantry.', ai: 'Same online and offline.' },
    ],
    lines: part(9),
    facts: [
      { label: 'p50 / p95', value: '17 / 19 ms', hot: true },
      { label: 'Budget', value: '100 ms' },
      { label: 'Repeat request', value: 'from cache' },
      { label: 'Kitchen after session', value: '3 of 10 (was 0)' },
    ],
    view: () => row(
      table({ title: 'request path', cols: ['when computed'],
        rows: [['daily'], ['hourly'], ['per request'], ['per request']],
        lead: (i) => ['models and vectors', 'candidates', 'features and ranking', 'session items'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_SERVE, 'python', 'api.py'), output(OUT_SERVE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'A/B test and present',
    title: 'Prove it online with an A/B test, then tell the story',
    kind: 'Step',
    body: [
      'An <strong>A/B test</strong> splits visitors at random between most-popular (control) and the two-stage system (treatment). In this simulation each arm had 20,000 visits: CTR 3.00 percent versus 3.67 percent, a lift of +0.68 points with a 95 percent interval of +0.32 to +1.03, z 3.76 and p 0.0002.',
      'Size the test before starting: detecting +0.3 points on a 3.1 percent base needs about <strong>52,000 visits per arm</strong>, so this test would likely have missed a smaller real gain. <strong>Guardrails</strong> such as p95 latency and returns rate must not get worse; both stayed within limits.',
      'The decision: ship, log impressions and clicks, retrain weekly, and keep a 5 percent random holdout to measure feedback loops. The interview story: the data and split, baselines, the models and their numbers, the two stages, cold start, diversity, serving, and the A/B result.',
    ],
    example: { title: 'Running the test', steps: [
      'Pick one primary metric and guardrails',
      'Size the test in advance',
      'Split users randomly, run full weeks',
      'Decide on the interval, not the peak',
    ] },
    note: { title: 'Interview tip', text: 'Be ready to whiteboard the full system: time-split evaluation, baselines, item CF and ALS candidates, a learned ranker, cold start, MMR and business rules, a 100 ms serving path, and an A/B test with sizing and guardrails, quoting the numbers you measured.' },
    plain: [
      { term: 'A/B test', means: 'Random split comparing two versions.', everyday: 'Two shop layouts on alternate days.', ai: 'Control vs treatment.' },
      { term: 'guardrail metric', means: 'Must not get worse.', everyday: 'Faster service, but no cold food.', ai: 'Latency, returns.' },
      { term: 'holdout', means: 'Users kept on a baseline.', everyday: 'A control group that never changes.', ai: '5 percent random.' },
    ],
    lines: part(10),
    facts: [
      { label: 'CTR control', value: '3.00 percent' },
      { label: 'CTR treatment', value: '3.67 percent', hot: true },
      { label: '95 percent interval', value: '+0.32 to +1.03 points' },
      { label: 'Needed for +0.3', value: 'about 52,000 per arm' },
    ],
    view: () => row(
      col(
        table({ title: 'A/B result (simulated)', cols: ['value'],
          rows: [['3.00%'], ['3.67%'], ['+0.68 points'], ['0.0002'], ['OK']],
          lead: (i) => ['control CTR', 'treatment CTR', 'lift', 'p-value', 'guardrails'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Split by time, beat popularity first, generate candidates cheaply, rank with a learned model, plan for cold start, re-rank for variety and rules, serve in milliseconds, and let an A/B test decide.', 'hot'),
      ),
      col(codeBox(PY_SHIP, 'python', 'ab_test.py'), output(OUT_SHIP, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Recommendation Engine',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 6, 7 and 10 come up most: offline evaluation, cold start, the two-stage design, and A/B testing. Expect a follow-up on how you would stop the system from recommending only popular items.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, present a recommender you built: the data and the time split, baselines, the candidate models, the ranker and its features, cold start, diversity and rules, serving latency, and how you would test it online, with your numbers.' },
    view: () => row(col(...RECO_QA.slice(0, 5)), col(...RECO_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is recall and NDCG; 2 is cosine similarity; 3 is factor memory; 4 is A/B test size; 5 is why candidates matter.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Run this pipeline on the public MovieLens 100K data set: split by time, report recall@10 and NDCG@10 for popularity, item CF, ALS and a two-stage ranker, add a cold-start view for new users, and write up what each stage added.' },
    lines: part(11),
    view: () => row(
      col(...RECO_PRACTICE_CARDS),
      col(
        codeBox(RECO_PY_PRACTICE, 'python', 'practice.py'),
        output(RECO_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
