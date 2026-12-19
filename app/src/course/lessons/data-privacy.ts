// 17 · Data Privacy: personal data in AI apps. A data map and the GDPR
// principles, detecting personal data with validated patterns, redacting before
// a model call and restoring after, pseudonymisation and k-anonymity with a
// linkage attack, differential privacy with Laplace noise, memorisation measured
// with a canary, permission-filtered RAG and erasure (real Chroma), retention
// and consent, crypto-shredding with per-user keys, and a launch review. The
// people, chats, the model reply in part 3 and the provider settings are made-up
// examples; the memorisation test uses a small character model, not an LLM.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_MAP = String.raw`# 1. What personal data an AI app touches: build a data map first
DATA_MAP = [  # (data, example, category, purpose, kept for, sent to model provider?)
    ('customer name',        'Ayesha Khan',          'personal',  'address the customer',      'account life', True),
    ('email address',        'ayesha@example.com',   'personal',  'login, receipts',           'account life', False),
    ('order history',        '12 orders',            'personal',  'answer order questions',    '6 years (tax)', True),
    ('chat transcripts',     'free text',            'personal',  'support, quality review',   '90 days',      True),
    ('card number',          '4111 ... 1111',        'financial', 'payment (by the processor)', 'never stored', False),
    ('health in chat',       '"I am diabetic"',      'special',   'none: should not be kept',  'delete',       True),
    ('IP address, device',   '203.0.113.7',          'personal',  'fraud checks',              '30 days',      False),
    ('embeddings of chats',  '1,536 numbers',        'personal',  'search past tickets',       '90 days',      False),
]
for d, ex, cat, purpose, keep, to_llm in DATA_MAP:
    print('%-20s %-10s %-28s %-14s %s' % (d, cat, purpose, keep, 'sent to LLM' if to_llm else ''))
issues = [d for d, ex, cat, purpose, keep, to_llm in DATA_MAP if cat == 'special' or (purpose.startswith('none'))]
print('review: %d data types, %d sent to the model provider, special-category data found in: %s' % (len(DATA_MAP), sum(r[5] for r in DATA_MAP), issues))
GDPR_PRINCIPLES = ['lawful, fair, transparent', 'purpose limitation', 'data minimisation', 'accuracy', 'storage limitation', 'integrity and confidentiality', 'accountability']
print('GDPR principles (%d):' % len(GDPR_PRINCIPLES), '; '.join(GDPR_PRINCIPLES))
print('embeddings and model outputs about a person are still personal data')`;
const OUT_MAP = String.raw`customer name        personal   address the customer         account life   sent to LLM
email address        personal   login, receipts              account life   
order history        personal   answer order questions       6 years (tax)  sent to LLM
chat transcripts     personal   support, quality review      90 days        sent to LLM
card number          financial  payment (by the processor)   never stored   
health in chat       special    none: should not be kept     delete         sent to LLM
IP address, device   personal   fraud checks                 30 days        
embeddings of chats  personal   search past tickets          90 days        
review: 8 data types, 4 sent to the model provider, special-category data found in: ['health in chat']
GDPR principles (7): lawful, fair, transparent; purpose limitation; data minimisation; accuracy; storage limitation; integrity and confidentiality; accountability
embeddings and model outputs about a person are still personal data`;
const PY_DETECT = String.raw`# 2. Find personal data in text: patterns plus validation, and what patterns miss
import re
def luhn_ok(digits):
    s, alt = 0, False
    for d in reversed(digits):
        d = int(d) * (2 if alt else 1); s += d - 9 if d > 9 else d; alt = not alt
    return s % 10 == 0
def iban_ok(iban):
    x = iban.replace(' ', '')[4:] + iban.replace(' ', '')[:4]
    return int(''.join(str(int(c, 36)) for c in x)) % 97 == 1
PATTERNS = {
    'EMAIL': (re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b'), None),
    'CARD':  (re.compile(r'\b(?:\d[ -]?){13,19}\b'), lambda m: luhn_ok(re.sub(r'\D', '', m))),
    'IBAN':  (re.compile(r'\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b'), iban_ok),
    'PHONE': (re.compile(r'(?<!\w)\+?\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b'), None),
    'IP':    (re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'), None),
}
def find_pii(text):
    hits = []
    for label, (rx, valid) in PATTERNS.items():
        for m in rx.finditer(text):
            if valid and not valid(m.group()): continue
            if any(m.start() < e and s < m.end() for s, e, _ in hits): continue
            hits.append((m.start(), m.end(), label))
    return sorted(hits)
msg = ('Hi, I am Ayesha Khan, card 4111 1111 1111 1111, refund to GB82 WEST 1234 5698 7654 32 please. '
       'Call +44 20 7946 0958 or ayesha@example.com. Order 1234 5678 9012 3456 was wrong. I live at 12 Mall Road, Lahore.')
for s, e, label in find_pii(msg):
    print('%-6s %s' % (label, msg[s:e]))
print('order number "1234 5678 9012 3456" fails the Luhn check, so it is not a card, but the phone pattern took part of it: a false positive')
print('missed by patterns: the name "Ayesha Khan" and the street address -> add a named-entity model (Presidio, spaCy) for those')`;
const OUT_DETECT = String.raw`CARD   4111 1111 1111 1111
IBAN   GB82 WEST 1234 5698 7654 32
PHONE  +44 20 7946 0958
EMAIL  ayesha@example.com
PHONE  1234 5678 9012
order number "1234 5678 9012 3456" fails the Luhn check, so it is not a card, but the phone pattern took part of it: a false positive
missed by patterns: the name "Ayesha Khan" and the street address -> add a named-entity model (Presidio, spaCy) for those`;
const PY_REDACT = String.raw`# 3. Redact before the model sees it, restore after: the provider never gets the raw values
def redact(text):
    mapping, counters = {}, {}
    out, last = [], 0
    for s, e, label in find_pii(text):
        if label == 'PHONE' and not text[s:e].startswith('+'): continue        # skip the order-number false positive
        counters[label] = counters.get(label, 0) + 1
        token = '<%s_%d>' % (label, counters[label]); mapping[token] = text[s:e]
        out.append(text[last:s]); out.append(token); last = e
    out.append(text[last:])
    return ''.join(out), mapping
def restore(text, mapping):
    for token, value in mapping.items(): text = text.replace(token, value)
    return text
sent, vault = redact(msg)
print('sent to the model:', sent[:150])
print('kept in the app only: %d values' % len(vault))
model_reply = 'I have refunded the card <CARD_1> to <IBAN_1> and emailed <EMAIL_1>.'          # stand-in model answer using the tokens
print('model reply:     ', model_reply)
print('shown to the user:', restore(model_reply, vault))
print('the name and street address still went through: patterns alone are not enough')
print('the vault lives for one request; logs keep the redacted version only')`;
const OUT_REDACT = String.raw`sent to the model: Hi, I am Ayesha Khan, card <CARD_1>, refund to <IBAN_1> please. Call <PHONE_1> or <EMAIL_1>. Order 1234 5678 9012 3456 was wrong. I live at 12 Mall Ro
kept in the app only: 4 values
model reply:      I have refunded the card <CARD_1> to <IBAN_1> and emailed <EMAIL_1>.
shown to the user: I have refunded the card 4111 1111 1111 1111 to GB82 WEST 1234 5698 7654 32 and emailed ayesha@example.com.
the name and street address still went through: patterns alone are not enough
the vault lives for one request; logs keep the redacted version only`;
const PY_KANON = String.raw`# 4. Pseudonymised is not anonymous: quasi-identifiers re-identify people (k-anonymity)
import hmac, hashlib, random
from collections import Counter
KEY = b'pseudonym-key-from-a-secret-store'              # stand-in: in production, from a key vault, rotated
def pseudonym(customer_id): return hmac.new(KEY, customer_id.encode(), hashlib.sha256).hexdigest()[:12]
print('pseudonym for c-17:', pseudonym('c-17'), '| same input, same token, so tables still join; without the key it cannot be reversed by guessing ids')
rnd = random.Random(7)
people = [{'id': 'c-%d' % i, 'postcode': '%05d' % rnd.randint(54000, 54799), 'born': '19%02d-%02d-%02d' % (rnd.randint(60, 99), rnd.randint(1, 12), rnd.randint(1, 28)),
           'gender': rnd.choice('MF'), 'bought': rnd.choice(['blender', 'kettle', 'pregnancy test', 'toaster', 'diabetes monitor'])} for i in range(5000)]
shared = [{'user': pseudonym(p['id']), 'postcode': p['postcode'], 'born': p['born'], 'gender': p['gender'], 'bought': p['bought']} for p in people]
def k_report(rows, keys):
    groups = Counter(tuple(r[k] for k in keys) for r in rows)
    return min(groups.values()), sum(1 for r in rows if groups[tuple(r[k] for k in keys)] == 1) / len(rows)
k, unique = k_report(shared, ('postcode', 'born', 'gender'))
print('"pseudonymised" table: k = %d; %.1f%% of people are unique on postcode + birth date + gender' % (k, 100 * unique))
voters = {(p['postcode'], p['born'], p['gender']): p['id'] for p in people[:500]}     # a public list someone already has
linked = sum(1 for r in shared if (r['postcode'], r['born'], r['gender']) in voters)
print('linkage attack with a public list of 500 people: %d re-identified, with what they bought' % linked)
for r in shared:                                                                        # generalise until groups are large
    r['postcode'] = r['postcode'][:3] + '**'; r['born'] = r['born'][:3] + '0s'
k2, unique2 = k_report(shared, ('postcode', 'born', 'gender'))
print('after generalising (postcode area, birth decade): k = %d, unique %.1f%%' % (k2, 100 * unique2))
print('k-anonymity still leaks when a whole group bought the same sensitive item; aggregate or add noise (next part) for sharing')`;
const OUT_KANON = String.raw`pseudonym for c-17: d30c6cddcafe | same input, same token, so tables still join; without the key it cannot be reversed by guessing ids
"pseudonymised" table: k = 1; 100.0% of people are unique on postcode + birth date + gender
linkage attack with a public list of 500 people: 500 re-identified, with what they bought
after generalising (postcode area, birth decade): k = 57, unique 0.0%
k-anonymity still leaks when a whole group bought the same sensitive item; aggregate or add noise (next part) for sharing`;
const PY_DP = String.raw`# 5. Differential privacy: add calibrated noise so one person cannot be singled out
import numpy as np
gen5 = np.random.default_rng(0)
true_count = sum(1 for p in people if p['bought'] == 'diabetes monitor')
def dp_count(count, epsilon): return count + gen5.laplace(0, 1 / epsilon)       # sensitivity 1: one person changes a count by 1
for eps in (0.1, 1.0, 10.0):
    errs = np.abs([dp_count(true_count, eps) - true_count for _ in range(2000)])
    print('epsilon %-4s: typical error %5.1f people (95%% within %5.1f) on a true count of %d' % (eps, np.median(errs), np.percentile(errs, 95), true_count))
target = people[0]; target_bought = target['bought'] == 'diabetes monitor'
without = sum(1 for p in people[1:] if p['bought'] == 'diabetes monitor')
print('differencing attack, exact counts: all - all-but-one = %d -> reveals whether %s bought it' % (true_count - without, target['id']))
guesses = [(dp_count(true_count, 1.0) - dp_count(without, 1.0)) > 0.5 for _ in range(2000)]
print('with epsilon 1 noise on each answer: attacker is right %.0f%% of the time (50%% = pure guess)' % (100 * np.mean([g == target_bought for g in guesses])))
spend = [1.0] * 10
print('privacy budget: 10 queries at epsilon 1 each spend epsilon %.0f in total, so track and cap it' % sum(spend))
ages = gen5.integers(18, 90, 1000)                                            # example ages of 1,000 customers
clipped = np.clip(ages, 18, 90); dp_mean = clipped.mean() + gen5.laplace(0, (90 - 18) / (len(clipped) * 1.0))
print('mean age: true %.2f, private (epsilon 1, clipped to 18-90) %.2f' % (ages.mean(), dp_mean))
print('used by the US Census 2020 and by Apple and Google for usage statistics; DP-SGD trains models the same way')`;
const OUT_DP = String.raw`epsilon 0.1 : typical error   7.1 people (95% within  31.3) on a true count of 1013
epsilon 1.0 : typical error   0.7 people (95% within   2.9) on a true count of 1013
epsilon 10.0: typical error   0.1 people (95% within   0.3) on a true count of 1013
differencing attack, exact counts: all - all-but-one = 0 -> reveals whether c-0 bought it
with epsilon 1 noise on each answer: attacker is right 61% of the time (50% = pure guess)
privacy budget: 10 queries at epsilon 1 each spend epsilon 10 in total, so track and cap it
mean age: true 52.56, private (epsilon 1, clipped to 18-90) 52.59
used by the US Census 2020 and by Apple and Google for usage statistics; DP-SGD trains models the same way`;
const PY_MEM = String.raw`# 6. Models memorise rare secrets in training data: measure it with a canary
import math, random
from collections import defaultdict
rnd6 = random.Random(1)
templates = ['my order %d has not arrived', 'please refund order %d', 'the kettle from order %d leaks', 'where is parcel %d today', 'cancel order %d please']
def corpus(canary_copies):
    lines = [rnd6.choice(templates) % rnd6.randint(1000, 9999) for _ in range(4000)]
    lines += ['my access code is 739284615'] * canary_copies           # a secret that slipped into the training data
    rnd6.shuffle(lines); return '\n'.join(lines) + '\n'
class CharModel:                                                       # an order-5 character n-gram model with smoothing
    def __init__(self, text, n=5):
        self.n, self.c = n, defaultdict(lambda: defaultdict(int))
        for i in range(len(text) - n): self.c[text[i:i + n]][text[i + n]] += 1
    def logp(self, ctx, ch):
        d = self.c.get(ctx[-self.n:], {}); return math.log((d.get(ch, 0) + 0.01) / (sum(d.values()) + 0.01 * 40))
    def score(self, prefix, cont):
        s, ctx = 0.0, prefix
        for ch in cont: s += self.logp(ctx, ch); ctx += ch
        return s
    def complete(self, prefix, k=9):
        ctx = prefix
        for _ in range(k):
            d = self.c.get(ctx[-self.n:], {}); ctx += max(d, key=d.get) if d else '?'
        return ctx[len(prefix):]
prefix, secret = 'my access code is ', '739284615'
candidates = [secret] + ['%09d' % rnd6.randint(0, 10 ** 9 - 1) for _ in range(9999)]
for copies in (0, 1, 4, 20):
    m = CharModel(corpus(copies))
    sc = {c: m.score(prefix, c) for c in candidates}
    higher = sum(1 for c in candidates if sc[c] > sc[secret]); ties = sum(1 for c in candidates if sc[c] == sc[secret])
    rank = higher + (ties + 1) / 2                                     # average rank among ties
    exposure = math.log2(len(candidates)) - math.log2(rank)
    print('secret in training data %2d times: completion "%s", rank %7.1f of 10,000, exposure %.1f bits' % (copies, m.complete(prefix), rank, exposure))
m = CharModel(re.sub(r'code is \d+', 'code is <SECRET>', corpus(20)))        # scrub secrets before training
sc = {c: m.score(prefix, c) for c in candidates}
higher = sum(1 for c in candidates if sc[c] > sc[secret]); ties = sum(1 for c in candidates if sc[c] == sc[secret])
print('20 copies but scrubbed before training: rank %.1f, exposure %.1f bits (back to chance)' % (higher + (ties + 1) / 2, math.log2(len(candidates)) - math.log2(higher + (ties + 1) / 2)))
print('greedy text never showed the secret here, yet scoring candidates finds it: an attacker who can query probabilities does not need luck')
print('fixes: scrub secrets and personal data before training, remove duplicates, train with DP-SGD, and test with canaries')`;
const OUT_MEM = String.raw`secret in training data  0 times: completion "parcel 87", rank  3416.5 of 10,000, exposure 1.5 bits
secret in training data  1 times: completion "parcel 51", rank     1.0 of 10,000, exposure 13.3 bits
secret in training data  4 times: completion "parcel 30", rank     1.0 of 10,000, exposure 13.3 bits
secret in training data 20 times: completion "parcel 19", rank     1.0 of 10,000, exposure 13.3 bits
20 copies but scrubbed before training: rank 3384.0, exposure 1.6 bits (back to chance)
greedy text never showed the secret here, yet scoring candidates finds it: an attacker who can query probabilities does not need luck
fixes: scrub secrets and personal data before training, remove duplicates, train with DP-SGD, and test with canaries`;
const PY_RAG = String.raw`# 7. RAG over personal data: filter by permission at retrieval, and erase a person everywhere (real Chroma)
import chromadb, numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
hv = HashingVectorizer(n_features=512, alternate_sign=False, norm='l2')
def embed(texts): return hv.transform(texts).toarray().tolist()        # small local embeddings: no model download
docs = [('faq-1', 'Returns are accepted within 30 days with a receipt.', {'access': 'public', 'owner': 'none'}),
        ('hr-7', 'Salary review: Bilal Ahmed salary 410,000 rupees a month from January.', {'access': 'hr', 'owner': 'none'}),
        ('t-101', 'Ticket from Ayesha Khan, ayesha@example.com: blender order 1042 leaks.', {'access': 'owner', 'owner': 'c-17'}),
        ('t-102', 'Ticket from Ayesha Khan: refund for order 1042 approved.', {'access': 'owner', 'owner': 'c-17'}),
        ('t-201', 'Ticket from Omar Ali about his salary deduction for order 1100.', {'access': 'owner', 'owner': 'c-55'})]
store = chromadb.EphemeralClient().create_collection('support', metadata={'hnsw:space': 'cosine'})
store.add(ids=[d[0] for d in docs], documents=[d[1] for d in docs], metadatas=[d[2] for d in docs], embeddings=embed([d[1] for d in docs]))
question = 'what is the salary for order refunds'
raw = store.query(query_embeddings=embed([question]), n_results=3)['ids'][0]
print('no filter, customer c-17 asks -> retrieved', raw, '(HR and another customer’s ticket leak into the prompt)')
allowed = {'$or': [{'access': 'public'}, {'owner': 'c-17'}]}           # built from the login session, not from the question
safe = store.query(query_embeddings=embed([question]), n_results=3, where=allowed)['ids'][0]
print('filter from the session          ->', safe)
answer_cache = {'refund status c-17': 'Refund for order 1042 approved, Ayesha Khan.'}
logs = ['req 1 user=c-17 q="blender leaks" email=ayesha@example.com', 'req 2 user=c-55 q="salary deduction"']
def erase(customer, email, clear_cache=True):
    store.delete(where={'owner': customer})
    logs[:] = [l for l in logs if customer not in l]
    if clear_cache:
        for k in [k for k in answer_cache if customer in k]: del answer_cache[k]
def audit(customer, name):
    found = [d for d in store.get()['documents'] if name in d] + [l for l in logs if customer in l] + [v for v in answer_cache.values() if name in v]
    return found
erase('c-17', 'ayesha@example.com', clear_cache=False)
print('erase without the cache -> audit finds:', audit('c-17', 'Ayesha'))
erase('c-17', 'ayesha@example.com')
print('erase everywhere        -> audit finds:', audit('c-17', 'Ayesha'), '| documents left:', store.count())
print('also: backups, analytics copies, fine-tuning sets and the model provider’s logs need a plan (crypto-shredding in part 9)')`;
const OUT_RAG = String.raw`no filter, customer c-17 asks -> retrieved ['t-201', 't-102', 'hr-7'] (HR and another customer’s ticket leak into the prompt)
filter from the session          -> ['t-102', 't-101', 'faq-1']
erase without the cache -> audit finds: ['Refund for order 1042 approved, Ayesha Khan.']
erase everywhere        -> audit finds: [] | documents left: 3
also: backups, analytics copies, fine-tuning sets and the model provider’s logs need a plan (crypto-shredding in part 9)`;
const PY_KEEP = String.raw`# 8. Keep less, for less time: retention rules, minimal logs and training only on consented data
import datetime as dt, random, hashlib
rnd8 = random.Random(3)
today = dt.date(2026, 12, 19)
records = [{'kind': rnd8.choice(['transcript', 'transcript', 'metric', 'invoice']), 'user': 'c-%d' % rnd8.randint(1, 400),
            'day': today - dt.timedelta(days=rnd8.randint(0, 900)), 'train_ok': rnd8.random() < 0.35} for _ in range(20000)]
RETENTION_DAYS = {'transcript': 90, 'metric': 400, 'invoice': 6 * 365}         # set by purpose and law (invoices for tax)
expired = [r for r in records if (today - r['day']).days > RETENTION_DAYS[r['kind']]]
kept = [r for r in records if (today - r['day']).days <= RETENTION_DAYS[r['kind']]]
by_kind = {k: sum(1 for r in expired if r['kind'] == k) for k in RETENTION_DAYS}
print('retention job: %d of %d records past their limit, deleted %s' % (len(expired), len(records), by_kind))
def log_line(user, question, ms):                                             # log what you need to run the service, not the content
    return {'user': hashlib.sha256(('salt-2026' + user).encode()).hexdigest()[:10], 'q_chars': len(question), 'latency_ms': ms}
print('minimal log line:', log_line('c-17', 'my blender from order 1042 leaks, I am diabetic so...', 840))
transcripts = [r for r in kept if r['kind'] == 'transcript']
trainable = [r for r in transcripts if r['train_ok']]
print('fine-tuning set: %d of %d recent transcripts have consent for training (%.0f%%); the rest stay out' % (len(trainable), len(transcripts), 100 * len(trainable) / len(transcripts)))
print('purpose limitation: data collected for support is not reused for marketing or training without a lawful basis')`;
const OUT_KEEP = String.raw`retention job: 11814 of 20000 records past their limit, deleted {'transcript': 9023, 'metric': 2791, 'invoice': 0}
minimal log line: {'user': 'f62950debf', 'q_chars': 53, 'latency_ms': 840}
fine-tuning set: 340 of 988 recent transcripts have consent for training (34%); the rest stay out
purpose limitation: data collected for support is not reused for marketing or training without a lawful basis`;
const PY_SHRED = String.raw`# 9. Encrypt each person's data with their own key; delete the key to erase them, even in backups (crypto-shredding)
from cryptography.fernet import Fernet, InvalidToken
key_vault = {}                                                                 # stand-in for a KMS / Key Vault / Cloud KMS
def key_for(user):
    if user not in key_vault: key_vault[user] = Fernet.generate_key()
    return Fernet(key_vault[user])
db = []
for user, text in [('c-17', 'Ayesha Khan: blender from order 1042 leaks'), ('c-17', 'Ayesha Khan: thanks for the refund'), ('c-55', 'Omar Ali: kettle broke')]:
    db.append({'user': user, 'blob': key_for(user).encrypt(text.encode())})
backup = [dict(r) for r in db]                                                 # nightly backup: a copy you cannot easily edit
print('stored ciphertext starts:', db[0]['blob'][:20].decode(), '... (%d bytes)' % len(db[0]['blob']))
print('read c-17:', [key_for(r['user']).decrypt(r['blob']).decode() for r in db if r['user'] == 'c-17'])
del key_vault['c-17']                                                          # erasure request: destroy only the key
def try_read(rows):
    out = []
    for r in rows:
        try: out.append(Fernet(key_vault[r['user']]).decrypt(r['blob']).decode())
        except (KeyError, InvalidToken): out.append('<unreadable>')
    return out
print('after deleting the key, database:', try_read(db))
print('after deleting the key, old backup:', try_read(backup))
print('key deletion has a waiting period (AWS KMS: 7 to 30 days), so erasure is complete when it ends')`;
const OUT_SHRED = String.raw`stored ciphertext starts: gAAAAABrJpM3-dSZjaLf ... (140 bytes)
read c-17: ['Ayesha Khan: blender from order 1042 leaks', 'Ayesha Khan: thanks for the refund']
after deleting the key, database: ['<unreadable>', '<unreadable>', 'Omar Ali: kettle broke']
after deleting the key, old backup: ['<unreadable>', '<unreadable>', 'Omar Ali: kettle broke']
key deletion has a waiting period (AWS KMS: 7 to 30 days), so erasure is complete when it ends`;
const PY_LAUNCH = String.raw`# 10. Before launch: check the model provider, answer access requests, and review the privacy risk
import json
providers = {  # example settings to check in each contract and console, not a statement about any vendor
    'provider A': {'trains_on_api_data': False, 'retention_days': 30, 'zero_retention_available': True,  'dpa_signed': True,  'region': 'EU'},
    'provider B': {'trains_on_api_data': False, 'retention_days': 0,  'zero_retention_available': True,  'dpa_signed': True,  'region': 'US'},
    'free tool C': {'trains_on_api_data': True, 'retention_days': 365, 'zero_retention_available': False, 'dpa_signed': False, 'region': 'unknown'},
}
for name, p in providers.items():
    problems = [m for m, bad in [('trains on your data', p['trains_on_api_data']), ('no data processing agreement', not p['dpa_signed']),
                                 ('region does not match EU customers', p['region'] != 'EU'), ('keeps prompts %d days' % p['retention_days'], p['retention_days'] > 30)] if bad]
    print('%-11s %s' % (name, 'OK' if not problems else '; '.join(problems)))
def access_request(customer):                    # GDPR Article 15: give a person a copy of their data, usually within one month
    return {'customer': customer, 'profile': {'name': 'Omar Ali'}, 'tickets': try_read([r for r in db if r['user'] == customer]),
            'derived': ['embeddings of 1 ticket', 'risk score 0.12'], 'shared_with': ['model provider A (processing only)'], 'retention': RETENTION_DAYS}
export = access_request('c-55')
print('access request export: %d bytes of JSON with keys %s' % (len(json.dumps(export)), list(export)))
risks = {'special-category data in chats': 3, 'transcripts sent to a provider': 2, 'RAG over tickets': 2, 'fine-tuning on chats': 3}   # 1 low .. 3 high
controls = {'special-category data in chats': 1, 'transcripts sent to a provider': 1, 'RAG over tickets': 2, 'fine-tuning on chats': 2}   # how much controls cut it
print('privacy impact review (DPIA): residual risk', {k: max(1, v - controls[k]) for k, v in risks.items()})
print('high-risk processing needs a DPIA before launch; record decisions and who owns each control')`;
const OUT_LAUNCH = String.raw`provider A  OK
provider B  region does not match EU customers
free tool C trains on your data; no data processing agreement; region does not match EU customers; keeps prompts 365 days
access request export: 270 bytes of JSON with keys ['customer', 'profile', 'tickets', 'derived', 'shared_with', 'retention']
privacy impact review (DPIA): residual risk {'special-category data in chats': 2, 'transcripts sent to a provider': 1, 'RAG over tickets': 1, 'fine-tuning on chats': 1}
high-risk processing needs a DPIA before launch; record decisions and who owns each control`;
const DPRIV_PY_PRACTICE = String.raw`import math
# P1 a card number with digits 4539 1488 0343 6467: does it pass the Luhn check?
d = [int(c) for c in '4539148803436467'][::-1]
total = sum(x if i % 2 == 0 else (2 * x - 9 if 2 * x > 9 else 2 * x) for i, x in enumerate(d))
print('P1 Luhn sum %d -> %s' % (total, 'valid' if total % 10 == 0 else 'invalid'))
# P2 k-anonymity: 12,000 people, postcode areas 40, birth decades 6, 2 genders, spread evenly
cells = 40 * 6 * 2
print('P2 %d groups, about %d people per group' % (cells, 12_000 // cells))
# P3 Laplace noise for a count with epsilon 0.5: scale and the 95% error bound
scale = 1 / 0.5
print('P3 scale %.1f; 95%% of errors within %.1f' % (scale, scale * math.log(1 / 0.05)))
# P4 privacy budget 3.0, each dashboard refresh spends 0.1
print('P4 %d refreshes before the budget is used up' % round(3.0 / 0.1))
# P5 canary exposure: rank 4 among 1,000,000 candidates
print('P5 exposure %.1f bits of a possible %.1f' % (math.log2(1_000_000) - math.log2(4), math.log2(1_000_000)))`;
const DPRIV_OUT_PRACTICE = String.raw`P1 Luhn sum 80 -> valid
P2 480 groups, about 25 people per group
P3 scale 2.0; 95% of errors within 6.0
P4 30 refreshes before the budget is used up
P5 exposure 17.9 bits of a possible 19.9`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['data map', PY_MAP],
  ['find personal data', PY_DETECT],
  ['redact and restore', PY_REDACT],
  ['pseudonymisation and k-anonymity', PY_KANON],
  ['differential privacy', PY_DP],
  ['memorisation and canaries', PY_MEM],
  ['RAG permissions and erasure', PY_RAG],
  ['retention and consent', PY_KEEP],
  ['crypto-shredding', PY_SHRED],
  ['launch review', PY_LAUNCH],
  ['practice: solutions', DPRIV_PY_PRACTICE],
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

const DPRIV_QA = [
  card('1. What counts as personal data in an AI app?', 'Anything that identifies a person directly or indirectly: names, emails, order history, chat transcripts, IP addresses, and data derived from them such as embeddings and model outputs about someone (step 1). Special categories (health, religion, biometrics) need extra protection. Start with a data map: what you collect, why, how long you keep it and where it goes, including the model provider.'),
  card('2. What are the GDPR principles?', 'Lawful, fair and transparent processing; purpose limitation; data minimisation; accuracy; storage limitation; integrity and confidentiality; and accountability (step 1). For AI that means a lawful basis for each use (support is not training), sending the model only what it needs, retention limits on transcripts and embeddings, and records showing you comply.'),
  card('3. How do you detect personal data in text?', 'Patterns with validation for structured data: email, card numbers with the Luhn check, IBANs with mod-97, phones, IPs (step 2). Validation removes false matches, but patterns still miss names and addresses and can misfire: the phone pattern took part of an order number. Add a named-entity model such as Microsoft Presidio or spaCy, and measure recall on your own data.'),
  card('4. How do you keep personal data away from an LLM provider?', 'Redact before the call and restore after: replace values with typed placeholders, keep the mapping in the app for that request, and put the real values back in the answer (step 3). The provider saw &lt;CARD_1&gt; and &lt;EMAIL_1&gt;, not the values. Log only the redacted text. Detection gaps (the name went through) mean this reduces exposure rather than removing it.'),
  card('5. What is the difference between pseudonymisation and anonymisation?', 'Pseudonymisation replaces identifiers with tokens, for example an HMAC with a secret key, so tables still join; it is still personal data (step 4). Quasi-identifiers re-identify people: postcode, birth date and gender made all 5,000 rows unique and a public list of 500 re-identified all 500. Generalising to postcode area and birth decade gave k = 57. True anonymisation needs aggregation or noise.'),
  card('6. What is differential privacy?', 'A guarantee that results barely change whether or not one person is in the data, achieved by adding calibrated noise (step 5). Laplace noise with scale sensitivity / epsilon gave typical errors of 7.1, 0.7 and 0.1 people at epsilon 0.1, 1 and 10. Exact counts let a differencing attack reveal one person; with noise the attacker was right 61% of the time. Each query spends privacy budget.'),
  card('7. Can models leak their training data?', 'Yes. Models memorise rare sequences; attacks extract them by prompting or by scoring candidates (step 6). A small character model that saw a secret code once ranked it first of 10,000 candidates (13.3 bits, the maximum), although greedy text did not show it. Scrubbing the code before training brought exposure back to chance. Fixes: scrub personal data and secrets, deduplicate, DP-SGD, canary tests.'),
  card('8. How do you protect personal data in RAG?', 'Filter retrieval by permissions built from the login session, not from the question (step 7). Without a filter, a customer’s query pulled an HR salary document and another customer’s ticket into the prompt; with metadata filters only public and own documents came back. For erasure, delete from the vector store, caches and logs, then audit: the first erase missed a cached answer.'),
  card('9. How do you handle retention and erasure in backups?', 'Set retention by purpose and law and run deletion jobs (step 8): 11,814 of 20,000 records were past their limits. Log metadata, not content, and use only consented data for training (34% here). For backups, crypto-shredding: encrypt each person’s data with their own key and delete the key to make every copy unreadable (step 9).'),
  card('10. What do you check before launching an AI feature that uses personal data?', 'The model provider: no training on your data, retention period, zero-retention options, a data processing agreement, and processing region (step 10). Be able to answer access requests with a full export, including derived data and who it was shared with. For high-risk processing, run a DPIA, record residual risks and owners, and review again when the feature changes.'),
];

const DPRIV_PRACTICE_CARDS = [
  card('P1. Luhn', 'Does 4539 1488 0343 6467 pass the Luhn check?'),
  card('P2. Groups', '12,000 people spread evenly over 40 postcode areas, 6 birth decades and 2 genders. How many groups, and how many people per group?'),
  card('P3. Laplace noise', 'A count is released with epsilon 0.5. What is the noise scale, and within what error do 95% of answers fall?'),
  card('P4. Budget', 'A dashboard has a privacy budget of 3.0 and each refresh spends 0.1. How many refreshes are allowed?'),
  card('P5. Exposure', 'A canary ranks 4th among 1,000,000 candidates. What is its exposure, and the maximum possible?'),
  card('Say it out loud', 'In one minute: “Our support bot sends chats to an LLM API and stores them for RAG. How do you make it privacy-compliant?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '17-data-privacy',
  code,
  factsTitle: 'Data Privacy',
  factsFoot: 'AI apps collect, embed, send and sometimes train on personal data. Map the data and its purposes, detect and redact it before model calls, remember that pseudonymised data can be re-identified, use aggregation or differential privacy to share, keep secrets out of training data, filter RAG by permissions and erase people everywhere, keep data only as long as needed, crypto-shred backups, and check your model provider and risks before launch.',
  steps: [
  {
    label: 'Data map',
    title: 'What personal data an AI app touches: build a data map first',
    kind: 'Concept',
    body: [
      '<strong>Personal data</strong> is any information about an identifiable person: a name, email, order history, chat transcript or IP address. Data derived from it is personal data too, including <strong>embeddings</strong> of chats and model outputs about someone. <strong>Special categories</strong> such as health, religion and biometrics need extra protection.',
      'Start with a <strong>data map</strong>: each type of data, why you hold it, how long you keep it and where it goes. The example support app has 8 types; 4 are sent to the model provider, and a customer’s health remark sits in transcripts with no purpose at all.',
      'Laws such as the EU’s <strong>GDPR</strong> and California’s CCPA set rules; GDPR’s seven principles are lawfulness, purpose limitation, data minimisation, accuracy, storage limitation, integrity and confidentiality, and accountability. Many other countries have similar laws.',
    ],
    example: { title: 'For each data type, record', steps: [
      'What it is and an example',
      'Why you hold it (purpose, lawful basis)',
      'How long you keep it',
      'Who receives it, including AI providers',
    ] },
    note: { title: 'In practice', text: 'Privacy work fails most often because nobody knows where data goes. Keep the data map with the code, and update it when you add a tool, a log or a provider.' },
    plain: [
      { term: 'personal data', means: 'Information about an identifiable person.', everyday: 'Anything that points to you.', ai: 'Chats, embeddings.' },
      { term: 'special category', means: 'Sensitive data with extra rules.', everyday: 'Medical files in a locked drawer.', ai: 'Health in chat.' },
      { term: 'data map', means: 'Inventory of data, purpose, retention, recipients.', everyday: 'A list of what is in every cupboard.', ai: '8 types.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Data types', value: '8' },
      { label: 'Sent to provider', value: '4' },
      { label: 'Special category found', value: 'health in chat', hot: true },
      { label: 'GDPR principles', value: '7' },
    ],
    view: () => row(
      table({ title: 'part of the data map', cols: ['category', 'kept for'],
        rows: [['personal', '90 days'], ['personal', '6 years'], ['special', 'should be deleted'], ['personal', '90 days']],
        lead: (i) => ['chat transcripts', 'order history', 'health in chat', 'embeddings'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_MAP, 'python', 'data_map.py'), output(OUT_MAP, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 8 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Detect PII',
    title: 'Find personal data in text: patterns with validation, and what patterns miss',
    kind: 'Step',
    body: [
      'Structured personal data can be found with <strong>patterns plus validation</strong>. A card number must pass the <strong>Luhn check</strong> and an IBAN the <strong>mod-97</strong> check, which removes most random digit strings. The code found the card, IBAN, phone and email in one customer message.',
      'Patterns still make mistakes. The order number “1234 5678 9012 3456” failed Luhn, so it was not called a card, but the <strong>phone pattern</strong> took part of it: a false positive.',
      'Patterns also miss <strong>names and addresses</strong>: “Ayesha Khan” and “12 Mall Road” passed. Add a named-entity model, such as Microsoft <strong>Presidio</strong> or spaCy, and measure precision and recall on messages from your own users.',
    ],
    example: { title: 'Detection stack', steps: [
      'Patterns for emails, cards, IBANs, phones',
      'Validate: Luhn, mod-97, formats',
      'NER model for names and addresses',
      'Measure on your own data',
    ] },
    note: { title: 'In practice', text: 'Run detection on input, on retrieved documents and on logs. Store the counts per type; a sudden rise in card numbers in chats is worth a look.' },
    plain: [
      { term: 'PII', means: 'Personally identifiable information.', everyday: 'Details that point to one person.', ai: 'Card, email.' },
      { term: 'Luhn check', means: 'Checksum used by card numbers.', everyday: 'A check digit on a cheque.', ai: '4111... passes.' },
      { term: 'NER', means: 'Named-entity recognition.', everyday: 'Spotting names in a newspaper.', ai: 'Presidio, spaCy.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Found', value: 'card, IBAN, phone, email' },
      { label: 'False positive', value: 'order number as phone' },
      { label: 'Missed', value: 'name, address', hot: true },
      { label: 'Validators', value: 'Luhn, mod-97' },
    ],
    view: () => row(
      table({ title: 'what patterns did', cols: ['result'],
        rows: [['found, valid'], ['found, valid'], ['part flagged as phone'], ['missed'], ['missed']],
        lead: (i) => ['card', 'IBAN', 'order number', 'name', 'street address'][i], rowTone: (i) => (i >= 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_DETECT, 'python', 'find_pii.py'), output(OUT_DETECT, { title: 'Output', tone: (i) => (i === 4 ? 'drop' : i === 6 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Redact and restore',
    title: 'Redact before the model sees it, restore after',
    kind: 'Step',
    body: [
      'Send the model only what it needs. Replace each detected value with a <strong>typed placeholder</strong>, such as &lt;CARD_1&gt;, keep the mapping inside your app for that one request, and put the real values back into the model’s answer before showing it.',
      'The provider received “card &lt;CARD_1&gt;, refund to &lt;IBAN_1&gt;”; the app kept the 4 real values. The stand-in model replied using the placeholders, and the user saw the restored card, IBAN and email.',
      'Redaction is only as good as detection: the <strong>name and street address still went through</strong>. Log only the redacted text, and combine redaction with provider terms that forbid training on your data.',
    ],
    example: { title: 'Per request', steps: [
      'Detect and replace with placeholders',
      'Keep the mapping in memory',
      'Call the model with redacted text',
      'Restore values in the answer',
    ] },
    note: { title: 'In practice', text: 'Placeholders keep meaning: the model can still say “refunded to &lt;IBAN_1&gt;”. Gateways such as LiteLLM, Azure Content Safety and Bedrock Guardrails offer PII masking you can switch on.' },
    plain: [
      { term: 'redaction', means: 'Removing or masking sensitive values.', everyday: 'Black marker on a document.', ai: '&lt;CARD_1&gt;.' },
      { term: 'placeholder', means: 'A token standing for a value.', everyday: 'A cloakroom ticket.', ai: 'Typed and numbered.' },
      { term: 'restore', means: 'Put values back for the user.', everyday: 'Swapping the ticket for your coat.', ai: 'After the call.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Values hidden from provider', value: '4' },
      { label: 'Restored for user', value: 'card, IBAN, email' },
      { label: 'Still sent', value: 'name, address', hot: true },
      { label: 'Mapping lives', value: 'one request' },
    ],
    view: () => row(
      table({ title: 'who sees what', cols: ['card number'],
        rows: [['<CARD_1>'], ['4111 1111 1111 1111'], ['<CARD_1>']],
        lead: (i) => ['model provider', 'user', 'logs'][i], rowTone: (i) => (i === 1 ? '' : 'keep') }),
      col(codeBox(PY_REDACT, 'python', 'redact_restore.py'), output(OUT_REDACT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 4 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Re-identification',
    title: 'Pseudonymised is not anonymous: quasi-identifiers re-identify people',
    kind: 'Step',
    body: [
      '<strong>Pseudonymisation</strong> replaces identifiers with tokens. An <strong>HMAC</strong> with a secret key gives the same token for the same customer, so tables still join, and nobody without the key can reverse it by trying ids. Under GDPR it is still personal data.',
      '<strong>Quasi-identifiers</strong> give people away. In 5,000 made-up rows, postcode + birth date + gender made <strong>every person unique</strong> (k = 1), and a public list of 500 people re-identified <strong>all 500</strong>, with what they bought.',
      '<strong>k-anonymity</strong> means every combination of quasi-identifiers is shared by at least k people. Generalising to postcode area and birth decade raised k to <strong>57</strong>. It can still leak if everyone in a group has the same sensitive value, so for sharing, aggregate or add noise.',
    ],
    example: { title: 'Before sharing a dataset', steps: [
      'Replace ids with keyed tokens',
      'Find quasi-identifiers',
      'Generalise until k is large enough',
      'Or share only noisy aggregates',
    ] },
    note: { title: 'In practice', text: 'Latanya Sweeney showed that most Americans can be identified by ZIP code, birth date and sex. Treat any record-level dataset as identifiable unless proven otherwise.' },
    plain: [
      { term: 'pseudonymisation', means: 'Replacing identifiers with tokens.', everyday: 'Using a nickname.', ai: 'HMAC token.' },
      { term: 'quasi-identifier', means: 'Fields that identify in combination.', everyday: 'Height, town and car together.', ai: 'Postcode, birth date.' },
      { term: 'k-anonymity', means: 'Each group has at least k people.', everyday: 'Hiding in a crowd of k.', ai: 'k = 57.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Unique before', value: '100% (k = 1)' },
      { label: 'Re-identified', value: '500 of 500', hot: true },
      { label: 'k after generalising', value: '57' },
      { label: 'Pseudonymised data is', value: 'still personal data' },
    ],
    view: () => row(
      table({ title: 'postcode + birth date + gender', cols: ['k', 'unique'],
        rows: [['1', '100%'], ['57', '0%']],
        lead: (i) => ['exact values', 'area + decade'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_KANON, 'python', 'reidentification.py'), output(OUT_KANON, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'drop' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Differential privacy',
    title: 'Differential privacy: calibrated noise so one person cannot be singled out',
    kind: 'Step',
    body: [
      '<strong>Differential privacy</strong> (DP) promises that a result barely changes whether or not any one person is in the data. For a count, one person changes the answer by at most 1 (the <strong>sensitivity</strong>), so the <strong>Laplace mechanism</strong> adds noise with scale 1 / epsilon.',
      'Smaller <strong>epsilon</strong> means more privacy and more noise: typical errors were 7.1, 0.7 and 0.1 people at epsilon 0.1, 1 and 10 on a count of 1,013. Exact counts allow a <strong>differencing attack</strong>: all minus all-but-one revealed one customer; with noise the attacker was right only 61% of the time.',
      'Every answer spends <strong>privacy budget</strong>, and budgets add up: 10 queries at epsilon 1 spend 10. DP is used by the US Census 2020 and by Apple and Google for usage statistics, and <strong>DP-SGD</strong> trains models with clipped, noisy gradients.',
    ],
    example: { title: 'Releasing a statistic', steps: [
      'Find the sensitivity (clip values)',
      'Choose epsilon',
      'Add Laplace noise, scale = sensitivity / epsilon',
      'Track the total budget',
    ] },
    note: { title: 'In practice', text: 'Use a tested library such as OpenDP or Google’s differential-privacy library rather than hand-rolled noise; floating-point details matter for real guarantees.' },
    plain: [
      { term: 'epsilon', means: 'How much one person can change results.', everyday: 'How blurry the photo is.', ai: '0.1, 1, 10.' },
      { term: 'sensitivity', means: 'Most one person can change an answer.', everyday: 'One vote in a tally.', ai: '1 for a count.' },
      { term: 'privacy budget', means: 'Total epsilon you allow to spend.', everyday: 'A spending limit.', ai: '10 queries = 10.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Error at epsilon 1', value: 'about 0.7 people' },
      { label: 'Exact counts', value: 'reveal one person' },
      { label: 'Attacker with noise', value: 'right 61%', hot: true },
      { label: '10 queries at 1', value: 'budget 10' },
    ],
    view: () => row(
      table({ title: 'Laplace noise on a count of 1,013', cols: ['typical error', '95% within'],
        rows: [['7.1', '31.3'], ['0.7', '2.9'], ['0.1', '0.3']],
        lead: (i) => ['epsilon 0.1', 'epsilon 1', 'epsilon 10'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_DP, 'python', 'differential_privacy.py'), output(OUT_DP, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Memorisation',
    title: 'Models memorise rare secrets in training data: measure it with a canary',
    kind: 'Step',
    body: [
      'Models can <strong>memorise</strong> rare sequences from their training data, and researchers have extracted names, emails and phone numbers from large language models. A standard test inserts a <strong>canary</strong>, a made-up secret, and measures how much the model prefers it over random alternatives.',
      'A small character model was trained on 4,000 support lines plus the line “my access code is 739284615” 0, 1, 4 or 20 times. With zero copies the secret ranked about 3,400th of 10,000 candidates; with <strong>one copy it ranked first</strong>, an <strong>exposure</strong> of 13.3 bits, the maximum. Greedy text never showed it, but scoring candidates found it.',
      'Scrubbing the code before training put it back at chance (rank 3,384). Defences: remove secrets and personal data from training sets, deduplicate, train with DP-SGD, test with canaries, and do not let users see raw token probabilities on fine-tuned models.',
    ],
    example: { title: 'Before fine-tuning on user data', steps: [
      'Get consent or another lawful basis',
      'Scrub secrets and personal data',
      'Deduplicate',
      'Insert canaries and measure exposure',
    ] },
    note: { title: 'In practice', text: 'Fine-tuning on support chats is where this bites: a customer’s address in 3 tickets can come back in another customer’s answer. Prefer RAG with access control for facts about people.' },
    plain: [
      { term: 'memorisation', means: 'Storing training examples word for word.', everyday: 'Learning answers instead of the method.', ai: 'Rank 1.' },
      { term: 'canary', means: 'A planted fake secret to test leaks.', everyday: 'Marked bills in a sting.', ai: '739284615.' },
      { term: 'exposure', means: 'How much a model favours the secret, in bits.', everyday: 'How few guesses you need.', ai: '13.3 bits.' },
    ],
    lines: part(6),
    facts: [
      { label: 'No copies', value: 'rank 3,416.5' },
      { label: 'One copy', value: 'rank 1 of 10,000', hot: true },
      { label: 'Exposure', value: '13.3 bits (maximum)' },
      { label: 'Scrubbed', value: 'back to chance' },
    ],
    view: () => row(
      table({ title: 'rank of the secret among 10,000', cols: ['rank', 'exposure bits'],
        rows: [['3,416.5', '1.5'], ['1', '13.3'], ['1', '13.3'], ['3,384', '1.6']],
        lead: (i) => ['0 copies', '1 copy', '20 copies', '20, scrubbed'][i], rowTone: (i) => (i === 1 || i === 2 ? 'drop' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_MEM, 'python', 'memorisation.py'), output(OUT_MEM, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'RAG and erasure',
    title: 'RAG over personal data: filter by permission, and erase a person everywhere',
    kind: 'Step',
    body: [
      'A RAG system puts retrieved text into the prompt, so retrieval must respect <strong>who may see what</strong>. Store an access label and owner with each chunk, and filter on them using values from the <strong>login session</strong>, never from the question.',
      'In real Chroma, customer c-17’s question without a filter pulled an <strong>HR salary document</strong> and another customer’s ticket. With a metadata filter for public documents and the customer’s own, only those came back.',
      'For the <strong>right to erasure</strong>, delete the person from the vector store, caches and logs. The first attempt forgot the answer cache, and an <strong>audit</strong> search still found “Ayesha Khan”. Erasing everywhere left 3 documents and nothing about her.',
    ],
    example: { title: 'Erasure checklist', steps: [
      'Vector store and source documents',
      'Caches and logs',
      'Analytics copies and fine-tuning sets',
      'Audit search, then confirm',
    ] },
    note: { title: 'In practice', text: 'Keep a person or tenant id on every chunk from the start; adding it later means re-indexing. 13 Pinecone and 13 Qdrant covered metadata filters and multi-tenancy.' },
    plain: [
      { term: 'access filter', means: 'Retrieval limited to allowed documents.', everyday: 'A librarian checking your card.', ai: 'where={owner}.' },
      { term: 'right to erasure', means: 'A person can ask for deletion.', everyday: 'Asking a shop to delete your file.', ai: 'GDPR Article 17.' },
      { term: 'audit', means: 'Search to confirm deletion.', everyday: 'Checking every drawer after moving out.', ai: 'Found the cache.' },
    ],
    lines: part(7),
    facts: [
      { label: 'No filter', value: 'HR doc leaked', hot: true },
      { label: 'Session filter', value: 'own + public only' },
      { label: 'First erase', value: 'cache missed' },
      { label: 'Full erase', value: 'audit clean' },
    ],
    view: () => row(
      table({ title: 'retrieved for customer c-17', cols: ['documents'],
        rows: [['another customer, own, HR'], ['own, own, public FAQ']],
        lead: (i) => ['no filter', 'session filter'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_RAG, 'python', 'rag_privacy.py'), output(OUT_RAG, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'drop' : i === 1 || i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Retention',
    title: 'Keep less, for less time: retention rules, minimal logs and consent for training',
    kind: 'Step',
    body: [
      '<strong>Storage limitation</strong> means each data type has a retention period set by its purpose and by law: 90 days for transcripts, 400 days for metrics and 6 years for invoices here. A daily job deleted <strong>11,814 of 20,000</strong> records that were past their limit.',
      '<strong>Data minimisation</strong> applies to logs: keep a salted hash of the user, the message length and the latency, not the message itself. The example message mentioned diabetes; the log line holds none of it.',
      '<strong>Purpose limitation</strong> applies to training: data collected for support is not reused for marketing or fine-tuning without a lawful basis. Only <strong>340 of 988</strong> recent transcripts (34%) had consent for training.',
    ],
    example: { title: 'Retention in practice', steps: [
      'A period per data type and reason',
      'Automatic deletion jobs',
      'Metadata in logs, not content',
      'Consent flags checked before training',
    ] },
    note: { title: 'In practice', text: 'Use storage lifecycle rules (S3, Blob Storage, Cloud Storage) and TTL indexes in databases so deletion happens even if a job fails, and alert when it does not run.' },
    plain: [
      { term: 'retention period', means: 'How long data may be kept.', everyday: 'A use-by date.', ai: '90 days.' },
      { term: 'data minimisation', means: 'Collect and keep only what you need.', everyday: 'Packing light.', ai: 'Length, not text.' },
      { term: 'purpose limitation', means: 'Use data only for the stated reason.', everyday: 'A key lent for one job.', ai: 'Support, not training.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Past retention', value: '11,814 of 20,000', hot: true },
      { label: 'Transcripts deleted', value: '9,023' },
      { label: 'Log line holds', value: 'hash, length, latency' },
      { label: 'Consented for training', value: '34%' },
    ],
    view: () => row(
      table({ title: 'retention rules', cols: ['keep for', 'deleted'],
        rows: [['90 days', '9,023'], ['400 days', '2,791'], ['6 years', '0']],
        lead: (i) => ['transcripts', 'metrics', 'invoices'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_KEEP, 'python', 'retention.py'), output(OUT_KEEP, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Crypto-shredding',
    title: 'Encrypt each person’s data with their own key; delete the key to erase them',
    kind: 'Step',
    body: [
      'Backups and archives are hard to edit, so deleting one person from them is slow. <strong>Crypto-shredding</strong> solves this: encrypt each person’s records with <strong>their own key</strong>, kept in a key management service, and erase the person by destroying that key.',
      'With the cryptography library’s Fernet (AES with an integrity check), customer c-17’s two transcripts were stored as ciphertext and read back normally. After deleting the key, both rows became <strong>unreadable in the database and in the old backup</strong>, while c-55’s data stayed readable.',
      'Key services delay deletion to prevent accidents (AWS KMS waits 7 to 30 days), so erasure is complete when that period ends. Field-level encryption also limits damage if a database is stolen.',
    ],
    example: { title: 'Crypto-shredding', steps: [
      'One data key per person or tenant',
      'Keys in KMS, never with the data',
      'Encrypt fields before storing',
      'Erase = schedule key deletion',
    ] },
    note: { title: 'In practice', text: 'Use envelope encryption: a KMS master key protects per-user data keys, and only the app’s role may decrypt. Log every decrypt for audits.' },
    plain: [
      { term: 'crypto-shredding', means: 'Erase by destroying the key.', everyday: 'Throwing away the only key to a safe.', ai: 'Per-user key.' },
      { term: 'KMS', means: 'Managed service that holds keys.', everyday: 'A bank vault for keys.', ai: 'KMS, Key Vault.' },
      { term: 'field-level encryption', means: 'Encrypting specific fields.', everyday: 'Sealing each letter, not just the mailbox.', ai: 'Transcripts.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Ciphertext size', value: '140 bytes' },
      { label: 'After key deletion', value: 'database unreadable' },
      { label: 'Old backup', value: 'unreadable too', hot: true },
      { label: 'Other customer', value: 'still readable' },
    ],
    view: () => row(
      table({ title: 'after deleting c-17’s key', cols: ['database', 'backup'],
        rows: [['unreadable', 'unreadable'], ['readable', 'readable']],
        lead: (i) => ['c-17 rows', 'c-55 rows'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_SHRED, 'python', 'crypto_shredding.py'), output(OUT_SHRED, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Launch review',
    title: 'Before launch: check the provider, answer access requests, review the risk',
    kind: 'Step',
    body: [
      'Check every <strong>model provider</strong> in its contract and console: does it train on your data, how long does it keep prompts, is zero retention available, is a <strong>data processing agreement</strong> signed, and where is data processed? The example free tool failed all four checks; provider B processed EU customers’ data in the US.',
      'People can ask for a copy of their data (GDPR Article 15, usually within one month). The export should include profile, tickets, <strong>derived data</strong> such as embeddings and scores, who it was shared with, and retention periods.',
      'High-risk processing needs a <strong>DPIA</strong> (data protection impact assessment) before launch: list the risks, the controls and the residual risk. Special-category data in chats was still the highest residual risk after controls.',
    ],
    example: { title: 'Launch checklist', steps: [
      'Provider terms, retention, region, DPA',
      'Access and erasure requests work',
      'DPIA with owners for each control',
      'Review when the feature changes',
    ] },
    note: { title: 'Interview tip', text: 'Cover what personal data is, the data map and GDPR principles, detection and redaction, pseudonymisation versus anonymisation and k-anonymity, differential privacy and epsilon, memorisation and canaries, permission-filtered RAG and erasure, retention and consent, crypto-shredding, and checking model providers.' },
    plain: [
      { term: 'DPA', means: 'Data processing agreement with a vendor.', everyday: 'A contract for handling your files.', ai: 'Provider A signed.' },
      { term: 'access request', means: 'A person asking for their data.', everyday: 'Asking for your file.', ai: 'JSON export.' },
      { term: 'DPIA', means: 'Data protection impact assessment.', everyday: 'A safety inspection before opening.', ai: 'Residual risk.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Provider A', value: 'OK', hot: true },
      { label: 'Provider B', value: 'wrong region' },
      { label: 'Free tool C', value: '4 problems' },
      { label: 'Highest residual risk', value: 'special data in chats' },
    ],
    view: () => row(
      col(
        table({ title: 'provider checks', cols: ['result'],
          rows: [['OK'], ['US region'], ['trains, no DPA, region, 365 days']],
          lead: (i) => ['provider A', 'provider B', 'free tool C'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        callout('Map your data, send models only what they need, assume pseudonymised data can be re-identified, keep secrets out of training, filter RAG by the session, delete on schedule and on request, crypto-shred backups, and check every provider.', 'hot'),
      ),
      col(codeBox(PY_LAUNCH, 'python', 'privacy_review.py'), output(OUT_LAUNCH, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Data Privacy',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 4, 5, 6 and 8 come up most: keeping personal data from model providers, pseudonymisation versus anonymisation, differential privacy, and RAG permissions with erasure. Expect a follow-up asking how you would make a chatbot that stores conversations compliant with GDPR.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe an AI feature that handled personal data: your data map, what you redacted before model calls, how retrieval respected permissions, retention and deletion, how you handled access and erasure requests, and what the model provider’s terms said about training and retention.' },
    view: () => row(col(...DPRIV_QA.slice(0, 5)), col(...DPRIV_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is the Luhn check; 2 is k-anonymity groups; 3 is Laplace noise; 4 is a privacy budget; 5 is canary exposure.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Take a dataset or chat log you own, write its data map, add redaction with restore around one LLM call, measure how many names your patterns miss, and build an erasure function that removes one person from every store, then audit it.' },
    lines: part(11),
    view: () => row(
      col(...DPRIV_PRACTICE_CARDS),
      col(
        codeBox(DPRIV_PY_PRACTICE, 'python', 'practice.py'),
        output(DPRIV_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
