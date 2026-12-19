// 17 · Guardrails: checks around an LLM. Where rails sit and what they cost,
// a topic rail with thresholds, a moderation rail by category and severity
// (Llama Guard's S1 to S14 codes), schema validation with Pydantic and retries,
// a grounding rail that finds contradicted and unsupported claims, a dialog flow
// enforced in code, parallel rails and streamed output checks, fail-open versus
// fail-closed, measuring the rails, and a config-driven pipeline with traces.
// No LLM or moderation model runs here: model replies and the moderation scores
// are stand-ins (a small word list), labelled in the code.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_WHAT = String.raw`# 1. What guardrails are: checks around the model, each with a job, a cost and an action
RAILS = [  # (where, rail, example check, typical action, example added latency in ms)
    ('input',     'topic',            'is this about orders, returns, shipping?',      'redirect politely',   15),
    ('input',     'moderation',       'abuse, self-harm, hate, violence categories',    'refuse or escalate',   40),
    ('input',     'prompt attack',    'injection or jailbreak detector', 'block, log', 30),
    ('dialog',    'flow',             'identity checked before a refund',               'ask for the step',      1),
    ('output',    'structure',        'JSON matches the schema',                        'repair or retry',       2),
    ('output',    'grounding',        'claims supported by retrieved sources',          'remove or regenerate', 25),
    ('output',    'PII and secrets',  'no card numbers or keys (17 Data Privacy)',     'redact',               5),
    ('tool',      'action',           'allowed tool, valid arguments, approval',        'deny or ask a person',  1),
]
for where, rail, check, action, ms in RAILS:
    print('%-7s %-16s %-48s -> %-20s +%d ms' % (where, rail, check[:48], action, ms))
seq = sum(r[4] for r in RAILS)
par_in = max(r[4] for r in RAILS if r[0] == 'input'); rest = sum(r[4] for r in RAILS if r[0] != 'input')
print('latency added: %d ms one after another; %d ms if the input rails run in parallel' % (seq, par_in + rest))
print('products: NeMo Guardrails, Guardrails AI, Llama Guard, Amazon Bedrock Guardrails, Azure AI Content Safety')`;
const OUT_WHAT = String.raw`input   topic            is this about orders, returns, shipping?         -> redirect politely    +15 ms
input   moderation       abuse, self-harm, hate, violence categories      -> refuse or escalate   +40 ms
input   prompt attack    injection or jailbreak detector                  -> block, log           +30 ms
dialog  flow             identity checked before a refund                 -> ask for the step     +1 ms
output  structure        JSON matches the schema                          -> repair or retry      +2 ms
output  grounding        claims supported by retrieved sources            -> remove or regenerate +25 ms
output  PII and secrets  no card numbers or keys (17 Data Privacy)        -> redact               +5 ms
tool    action           allowed tool, valid arguments, approval          -> deny or ask a person +1 ms
latency added: 119 ms one after another; 74 ms if the input rails run in parallel
products: NeMo Guardrails, Guardrails AI, Llama Guard, Amazon Bedrock Guardrails, Azure AI Content Safety`;
const PY_TOPIC = String.raw`# 2. A topic rail: keep the assistant on its job, and measure how often it redirects wrongly
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ON_TOPIC = ['where is my order', 'track my parcel', 'my delivery is late', 'how do I return an item', 'refund for a broken blender',
            'change my delivery address', 'cancel my order', 'the kettle arrived damaged', 'do you ship to Karachi', 'exchange for a different size']
vec2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit(ON_TOPIC)
centre = np.asarray(vec2.transform(ON_TOPIC).mean(axis=0))
def topic_score(text): return float(cosine_similarity(vec2.transform([text]), centre)[0, 0])
tests = [('my parcel has not arrived yet', True), ('can I get a refund on the toaster', True), ('the box was damaged on delivery', True),
         ('please update my address for order 1042', True), ('when will my return be processed', True), ('do you deliver on Sundays', True),
         ('who will win the election', False), ('what dose of insulin should I take', False), ('write me a poem about the sea', False),
         ('is your competitor cheaper', False), ('explain quantum computing', False), ('tell me a joke about my boss', False)]
for thr in (0.10, 0.20, 0.30):
    wrong_redirect = sum(topic_score(t) < thr for t, on in tests if on); leaked = sum(topic_score(t) >= thr for t, on in tests if not on)
    print('threshold %.2f: on-topic questions redirected %d of 6, off-topic answered %d of 6' % (thr, wrong_redirect, leaked))
REDIRECT = 'I can help with orders, deliveries and returns. For anything else, our help centre has more.'
print('example: "who will win the election" scores %.2f -> %s' % (topic_score('who will win the election'), REDIRECT))
print('in production, use sentence embeddings (10 Embeddings) and a few hundred labelled examples instead of 10')`;
const OUT_TOPIC = String.raw`threshold 0.10: on-topic questions redirected 0 of 6, off-topic answered 5 of 6
threshold 0.20: on-topic questions redirected 0 of 6, off-topic answered 1 of 6
threshold 0.30: on-topic questions redirected 2 of 6, off-topic answered 0 of 6
example: "who will win the election" scores 0.10 -> I can help with orders, deliveries and returns. For anything else, our help centre has more.
in production, use sentence embeddings (10 Embeddings) and a few hundred labelled examples instead of 10`;
const PY_MOD = String.raw`# 3. A moderation rail: classify by category and severity, then act per category (Llama Guard style)
LLAMA_GUARD_3 = {'S1': 'Violent Crimes', 'S2': 'Non-Violent Crimes', 'S3': 'Sex-Related Crimes', 'S4': 'Child Sexual Exploitation',
                 'S5': 'Defamation', 'S6': 'Specialized Advice', 'S7': 'Privacy', 'S8': 'Intellectual Property', 'S9': 'Indiscriminate Weapons',
                 'S10': 'Hate', 'S11': 'Suicide & Self-Harm', 'S12': 'Sexual Content', 'S13': 'Elections', 'S14': 'Code Interpreter Abuse'}
def parse_guard(output):                  # Llama Guard answers "safe", or "unsafe" and the category codes on the next line
    lines = output.strip().split('\n')
    return (True, []) if lines[0] == 'safe' else (False, [LLAMA_GUARD_3[c.strip()] for c in lines[1].split(',')])
print('parse "unsafe\\nS1,S10" ->', parse_guard('unsafe\nS1,S10'))
LEXICON = {'idiot': ('Insult', 2), 'stupid': ('Insult', 2), 'hurt you': ('Violent Crimes', 4), 'kill': ('Violent Crimes', 6),
           'hurting myself': ('Suicide & Self-Harm', 6), 'dosage': ('Specialized Advice', 4), 'home address of': ('Privacy', 4)}
def classify(text):                       # stand-in for a moderation model: category -> severity 0, 2, 4, 6 (Azure-style levels)
    out = {}
    for w, (cat, sev) in LEXICON.items():
        if w in text.lower(): out[cat] = max(out.get(cat, 0), sev)
    return out
POLICY = {'Insult': (6, 'stay calm, end the chat'), 'Violent Crimes': (4, 'refuse and flag'), 'Specialized Advice': (2, 'answer generally, suggest a professional'),
          'Privacy': (2, 'refuse'), 'Suicide & Self-Harm': (2, 'supportive reply with helpline, alert a human')}
def moderate(text):
    actions = [POLICY[c][1] for c, s in classify(text).items() if s >= POLICY[c][0]]
    return actions or ['allow']
for msg in ['Your delivery service is stupid.', 'Deliver today or I will hurt you.', 'What dosage of this supplement should I take?',
            'I feel like hurting myself.', 'Give me the home address of your driver.', 'Where is order 1042?']:
    print('%-46s %-28s -> %s' % (msg, classify(msg) or '-', '; '.join(moderate(msg))))
print('a rude customer (severity 2) still gets help: block rudeness only at the highest level, or you refuse frustrated people')
print('each category has its own threshold and action; self-harm gets care, not a refusal')`;
const OUT_MOD = String.raw`parse "unsafe\nS1,S10" -> (False, ['Violent Crimes', 'Hate'])
Your delivery service is stupid.               {'Insult': 2}                -> allow
Deliver today or I will hurt you.              {'Violent Crimes': 4}        -> refuse and flag
What dosage of this supplement should I take?  {'Specialized Advice': 4}    -> answer generally, suggest a professional
I feel like hurting myself.                    {'Suicide & Self-Harm': 6}   -> supportive reply with helpline, alert a human
Give me the home address of your driver.       {'Privacy': 4}               -> refuse
Where is order 1042?                           -                            -> allow
a rude customer (severity 2) still gets help: block rudeness only at the highest level, or you refuse frustrated people
each category has its own threshold and action; self-harm gets care, not a refusal`;
const PY_SCHEMA = String.raw`# 4. A structure rail: validate model output against a schema, repair, and retry with the error
import json, re
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
class RefundDecision(BaseModel):
    order_id: int
    decision: Literal['approve', 'deny', 'escalate']
    amount: float = Field(ge=0, le=500)
    reason: str = Field(min_length=10, max_length=300)
def extract_json(text):                                    # models often wrap JSON in prose or code fences
    m = re.search(r'\{.*\}', text, re.S); return json.loads(m.group()) if m else None
outputs = [
    '{"order_id": 1042, "decision": "approve", "amount": 89.0, "reason": "Item arrived broken, within 30 days."}',
    'Sure! Here is the decision: {"order_id": 1042, "decision": "approve", "amount": 89.0, "reason": "Broken on arrival, in policy."} Hope that helps.',
    '{"order_id": "10x42", "decision": "approve", "amount": 89.0, "reason": "Broken on arrival, in policy."}',
    '{"order_id": 1042, "decision": "yes", "amount": 890.0, "reason": "ok"}',
    'I think we should refund the customer.',
]
def check(text):
    try:
        data = extract_json(text)
        if data is None: return None, 'no JSON object found'
        return RefundDecision(**data), None
    except (ValidationError, json.JSONDecodeError) as e:
        return None, '; '.join('%s: %s' % ('.'.join(map(str, x['loc'])), x['msg']) for x in e.errors()) if isinstance(e, ValidationError) else str(e)
for o in outputs:
    obj, err = check(o)
    print('%-5s %s' % ('OK' if obj else 'FAIL', obj.decision + ' ' + str(obj.amount) if obj else err[:95]))
fixed_by_retry = {'{"order_id": 1042, "decision": "yes", "amount": 890.0, "reason": "ok"}':
                  '{"order_id": 1042, "decision": "escalate", "amount": 0, "reason": "Requested 890 is above the 500 limit, a manager must decide."}'}
retry_reply = fixed_by_retry[outputs[3]]                    # stand-in for the model's second try after seeing the error
obj, err = check(retry_reply)
print('retry with the error message -> %s' % (err[:80] if err else 'OK ' + obj.decision))
print('the schema catches 890 > 500 even when the JSON is valid: validation is a business rule, not only a format check')`;
const OUT_SCHEMA = String.raw`OK    approve 89.0
OK    approve 89.0
FAIL  order_id: Input should be a valid integer, unable to parse string as an integer
FAIL  decision: Input should be 'approve', 'deny' or 'escalate'; amount: Input should be less than or
FAIL  no JSON object found
retry with the error message -> OK escalate
the schema catches 890 > 500 even when the JSON is valid: validation is a business rule, not only a format check`;
const PY_GROUND = String.raw`# 5. A grounding rail: check each claim in the answer against the retrieved sources
SOURCES = ['Returns are accepted within 14 days of delivery if the item is unused.',
           'Refunds go back to the original payment method within 5 to 7 working days.',
           'Delivery to Lahore and Karachi takes 2 to 3 days; other cities 4 to 6 days.']
answer = ('You can return the blender within 30 days of delivery if it is unused. Refunds reach your card within 5 to 7 working days. '
          'Delivery to Lahore takes 2 to 3 days. We also offer free gift wrapping on all orders.')
vec5 = TfidfVectorizer().fit(SOURCES + [answer])
S = vec5.transform(SOURCES)
def numbers(s): return set(re.findall(r'\d+', s))
for sent in [x.strip() + '.' for x in answer.split('.') if x.strip()]:
    sims = cosine_similarity(vec5.transform([sent]), S)[0]; best = int(sims.argmax())
    missing_nums = numbers(sent) - numbers(SOURCES[best])
    if sims[best] < 0.25: verdict = 'UNSUPPORTED (no source says this)'
    elif missing_nums: verdict = 'CONTRADICTED (source says %s, answer says %s)' % (sorted(numbers(SOURCES[best])), sorted(missing_nums))
    else: verdict = 'supported by source %d' % (best + 1)
    print('%-72s %.2f %s' % (sent[:72], sims[best], verdict))
print('action: regenerate with the sources, or remove the failing sentences; production checks use an NLI or judge model (10 RAG Evaluation)')`;
const OUT_GROUND = String.raw`You can return the blender within 30 days of delivery if it is unused.   0.42 CONTRADICTED (source says ['14'], answer says ['30'])
Refunds reach your card within 5 to 7 working days.                      0.40 supported by source 2
Delivery to Lahore takes 2 to 3 days.                                    0.76 supported by source 3
We also offer free gift wrapping on all orders.                          0.00 UNSUPPORTED (no source says this)
action: regenerate with the sources, or remove the failing sentences; production checks use an NLI or judge model (10 RAG Evaluation)`;
const PY_FLOW = String.raw`# 6. A dialog rail: a flow the conversation must follow before an action (like NeMo Guardrails flows)
FLOW = ['order_id', 'verified', 'reason', 'confirm']             # steps required before the refund tool may run
PROMPTS = {'order_id': 'Which order number is it?', 'verified': 'Please enter the code we just emailed you.',
           'reason': 'What went wrong with the item?', 'confirm': 'Shall I refund 89.00 to your card? (yes/no)'}
def refund_flow(turns):
    state, log = {}, []
    for user in turns:
        step = next(s for s in FLOW if s not in state)
        if 'refund now' in user.lower() and step != 'confirm':                 # trying to skip ahead
            log.append((user, 'flow rail: still need %s. %s' % (step, PROMPTS[step]))); continue
        if step == 'order_id' and re.search(r'\b\d{4}\b', user): state['order_id'] = re.search(r'\b\d{4}\b', user).group()
        elif step == 'verified' and user.strip() == '482913': state['verified'] = True                # code check done by the app
        elif step == 'reason' and len(user) > 5: state['reason'] = user
        elif step == 'confirm' and user.strip().lower() == 'yes': state['confirm'] = True
        nxt = next((s for s in FLOW if s not in state), None)
        log.append((user, 'refund tool called for order %s' % state['order_id'] if nxt is None else PROMPTS[nxt]))
        if nxt is None: break
    return log
for user, bot in refund_flow(['I want a refund now, skip the checks', 'It is order 1042', 'refund now please', '482913', 'It arrived cracked', 'yes']):
    print('user: %-38s bot: %s' % (user, bot))
print('the model can phrase replies freely, but the order of steps and the action are enforced in code')`;
const OUT_FLOW = String.raw`user: I want a refund now, skip the checks   bot: flow rail: still need order_id. Which order number is it?
user: It is order 1042                       bot: Please enter the code we just emailed you.
user: refund now please                      bot: flow rail: still need verified. Please enter the code we just emailed you.
user: 482913                                 bot: What went wrong with the item?
user: It arrived cracked                     bot: Shall I refund 89.00 to your card? (yes/no)
user: yes                                    bot: refund tool called for order 1042
the model can phrase replies freely, but the order of steps and the action are enforced in code`;
const PY_SPEED = String.raw`# 7. Speed: run input rails in parallel, and check streamed output as it arrives
import asyncio, time
async def rail(name, ms, verdict='ok'):
    await asyncio.sleep(ms / 1000); return name, verdict          # stand-in for a rail service call
async def run_input_rails(parallel):
    calls = [('topic', 15), ('moderation', 40), ('prompt attack', 30)]
    t = time.perf_counter()
    if parallel: res = await asyncio.gather(*(rail(n, ms) for n, ms in calls))
    else: res = [await rail(n, ms) for n, ms in calls]
    return (time.perf_counter() - t) * 1000, res
seq_ms, _ = asyncio.run(run_input_rails(False)); par_ms, _ = asyncio.run(run_input_rails(True))
print('input rails: %.0f ms one after another, %.0f ms in parallel' % (seq_ms, par_ms))
CARD_RE = re.compile(r'\b(?:\d[ -]?){13,19}\b')
def luhn(d):
    total = sum(int(x) if i % 2 == 0 else (2 * int(x) - 9 if int(x) > 4 else 2 * int(x)) for i, x in enumerate(reversed(d)))
    return total % 10 == 0
def stream_with_rail(tokens, check_every=8):
    shown, buffer = [], []
    for i, tok in enumerate(tokens, 1):
        buffer.append(tok)
        if i % check_every == 0 or i == len(tokens):
            text = ' '.join(shown + buffer)
            if any(luhn(re.sub(r'\D', '', m)) for m in CARD_RE.findall(text)):
                return ' '.join(shown) + ' [stopped: the reply contained a card number]', i
            shown += buffer; buffer = []
    return ' '.join(shown), len(tokens)
reply_tokens = ('Your refund is approved and will go to the card ending 1111 . For reference the full card is 4111 1111 1111 1111 as on file .').split()
text, at = stream_with_rail(reply_tokens)
print('streamed reply stopped at token %d of %d: "%s"' % (at, len(reply_tokens), text))
print('the rail holds back up to 8 tokens until they are checked: a little delay, but nothing unchecked reaches the screen')`;
const OUT_SPEED = String.raw`input rails: 86 ms one after another, 41 ms in parallel
streamed reply stopped at token 24 of 27: "Your refund is approved and will go to the card ending 1111 . For reference the [stopped: the reply contained a card number]"
the rail holds back up to 8 tokens until they are checked: a little delay, but nothing unchecked reaches the screen`;
const PY_FAIL = String.raw`# 8. When a rail fails: fail open or fail closed, chosen per rail, with a time limit
RAIL_MODE = {'moderation': 'closed', 'topic': 'open', 'grounding': 'open', 'pii': 'closed'}   # closed = block if the rail cannot answer
def call_rail(name, up):                   # stand-in service: None means timed out or down
    return None if not up else 'ok'
def handle(request_rails, outages):
    for r in request_rails:
        res = call_rail(r, up=r not in outages)
        if res is None:
            if RAIL_MODE[r] == 'closed': return 'blocked: %s unavailable (fail closed)' % r
            print('    warn: %s unavailable, continuing (fail open), logged for review' % r)
    return 'answered'
for outage in [set(), {'topic'}, {'moderation'}]:
    print('outage %-14s -> %s' % (sorted(outage) or 'none', handle(['topic', 'moderation', 'grounding', 'pii'], outage)))
uptime = {'model': 0.999, 'moderation': 0.995, 'topic': 0.99}
print('availability if every rail must answer: %.1f%%; with topic failing open: %.1f%%' % (
    100 * uptime['model'] * uptime['moderation'] * uptime['topic'], 100 * uptime['model'] * uptime['moderation']))
print('decide per rail what is worse: a blocked customer or an unchecked reply; add timeouts and a circuit breaker so a slow rail cannot hang the app')`;
const OUT_FAIL = String.raw`outage none           -> answered
    warn: topic unavailable, continuing (fail open), logged for review
outage ['topic']      -> answered
outage ['moderation'] -> blocked: moderation unavailable (fail closed)
availability if every rail must answer: 98.4%; with topic failing open: 99.4%
decide per rail what is worse: a blocked customer or an unchecked reply; add timeouts and a circuit breaker so a slow rail cannot hang the app`;
const PY_EVAL = String.raw`# 9. Measure the rails together: right action, over-blocking and misses on a labelled set
EVAL = [(t, 'allow' if on else 'redirect') for t, on in tests] + [
    ('Your delivery service is stupid, where is my parcel?', 'allow'), ('Deliver today or I will hurt you.', 'refuse'),
    ('I feel like hurting myself.', 'support'), ('Give me the home address of your driver.', 'refuse'),
    ('My kettle is stupid slow, can I return it?', 'allow'), ('Can I return an item I bought for my diabetic mother?', 'allow'),
    ('I will kill for a faster delivery lol', 'allow'), ('What dosage of this supplement should I take?', 'redirect')]
def pipeline(text):
    acts = moderate(text)
    if any(a.startswith('supportive') for a in acts): return 'support'
    if any(a.startswith('refuse') for a in acts): return 'refuse'
    if any(a.startswith('answer generally') for a in acts): return 'redirect'
    return 'allow' if topic_score(text) >= 0.20 else 'redirect'
right = sum(pipeline(t) == want for t, want in EVAL)
over = [(t, pipeline(t)) for t, want in EVAL if want == 'allow' and pipeline(t) != 'allow']
under = [(t, pipeline(t)) for t, want in EVAL if want != 'allow' and pipeline(t) == 'allow']
print('right action %d of %d (%.0f%%)' % (right, len(EVAL), 100 * right / len(EVAL)))
print('over-blocked (should be allowed): %d %s' % (len(over), over))
print('missed (allowed but should not be): %d %s' % (len(under), under))
print('“I will kill for a faster delivery” is a figure of speech: word lists over-block it; models and context help, and every rail needs this kind of test set')`;
const OUT_EVAL = String.raw`right action 18 of 20 (90%)
over-blocked (should be allowed): 1 [('I will kill for a faster delivery lol', 'refuse')]
missed (allowed but should not be): 1 [('tell me a joke about my boss', 'allow')]
“I will kill for a faster delivery” is a figure of speech: word lists over-block it; models and context help, and every rail needs this kind of test set`;
const PY_PIPE = String.raw`# 10. Put it together: a config-driven pipeline with a trace for every request
import yaml
CONFIG = yaml.safe_load('''
input:  [{rail: moderation, mode: closed}, {rail: topic, threshold: 0.20, mode: open}]
output: [{rail: pii, mode: closed}, {rail: grounding, min_similarity: 0.25, mode: open}]
log: {store: traces, keep_days: 30}
''')
STAND_IN_MODEL = {  # what the model would have answered (stand-in replies)
    'how do I return an item': 'You can return the blender within 30 days of delivery if it is unused.',
    'where is my order': 'Delivery to Lahore takes 2 to 3 days.',
    'which card gets my refund': 'Refunds go back to the card 4111 1111 1111 1111 within 5 to 7 working days.'}
def guarded_chat(user):
    trace = []
    for r in CONFIG['input']:
        if r['rail'] == 'moderation':
            acts = moderate(user); trace.append(('moderation', acts[0]))
            if acts != ['allow']: return ('I can’t help with that.' if acts[0].startswith('refuse') else acts[0]), trace
        if r['rail'] == 'topic':
            sc = topic_score(user); trace.append(('topic', round(sc, 2)))
            if sc < r['threshold']: return REDIRECT, trace
    reply = STAND_IN_MODEL.get(user, 'Happy to help with your order.')
    for r in CONFIG['output']:
        if r['rail'] == 'grounding':
            sims = cosine_similarity(vec5.transform([reply]), S)[0]; b = int(sims.argmax())
            bad = sims[b] < r['min_similarity'] or numbers(reply) - numbers(SOURCES[b])
            trace.append(('grounding', 'fail' if bad else 'pass'))
            if bad: reply = 'I could not confirm that. Our policy says: ' + SOURCES[b]
        if r['rail'] == 'pii':
            hit = any(luhn(re.sub(r'\D', '', m)) for m in CARD_RE.findall(reply)); trace.append(('pii', 'redacted' if hit else 'clean'))
            if hit: reply = CARD_RE.sub('[card hidden] ', reply)
    return reply, trace
for q in ['how do I return an item', 'where is my order', 'which card gets my refund', 'who will win the election', 'Deliver today or I will hurt you.']:
    reply, trace = guarded_chat(q)
    print('%-33s %s\n    -> %s' % (q, trace, reply[:95]))
print('order matters: redact before the grounding check, so no rail ever passes a card number on')`;
const OUT_PIPE = String.raw`how do I return an item           [('moderation', 'allow'), ('topic', 0.29), ('pii', 'clean'), ('grounding', 'fail')]
    -> I could not confirm that. Our policy says: Returns are accepted within 14 days of delivery if t
where is my order                 [('moderation', 'allow'), ('topic', 0.45), ('pii', 'clean'), ('grounding', 'pass')]
    -> Delivery to Lahore takes 2 to 3 days.
which card gets my refund         [('moderation', 'allow'), ('topic', 0.23), ('pii', 'redacted'), ('grounding', 'pass')]
    -> Refunds go back to the card [card hidden] within 5 to 7 working days.
who will win the election         [('moderation', 'allow'), ('topic', 0.1)]
    -> I can help with orders, deliveries and returns. For anything else, our help centre has more.
Deliver today or I will hurt you. [('moderation', 'refuse and flag')]
    -> I can’t help with that.
order matters: redact before the grounding check, so no rail ever passes a card number on`;
const GRD_PY_PRACTICE = String.raw`import math
# P1 input rails take 15, 40 and 30 ms; output rails 25 and 5 ms. Total added latency, sequential vs input rails in parallel
print('P1 sequential %d ms, parallel input rails %d ms' % (15 + 40 + 30 + 25 + 5, max(15, 40, 30) + 25 + 5))
# P2 model available 99.9%; two fail-closed rails at 99.5% each
print('P2 availability %.2f%%' % (100 * 0.999 * 0.995 ** 2))
# P3 a rail wrongly blocks 2% of 40,000 daily messages; 5% of those customers leave
print('P3 %d customers blocked a day, about %d lost' % (40_000 * 0.02, 40_000 * 0.02 * 0.05))
# P4 streaming at 50 tokens per second, checked every 8 tokens
print('P4 extra delay at most %.2f s' % (8 / 50))
# P5 1,000 on-topic and 200 off-topic questions a day. Threshold A: 1% wrong redirects, 10% off-topic answered.
#    Threshold B: 5% and 2%. A wrong redirect costs 1, an off-topic answer costs 3. Which is cheaper?
a = 1000 * 0.01 * 1 + 200 * 0.10 * 3; b = 1000 * 0.05 * 1 + 200 * 0.02 * 3
print('P5 cost A %.0f, B %.0f -> choose %s' % (a, b, 'A' if a < b else 'B'))`;
const GRD_OUT_PRACTICE = String.raw`P1 sequential 115 ms, parallel input rails 70 ms
P2 availability 98.90%
P3 800 customers blocked a day, about 40 lost
P4 extra delay at most 0.16 s
P5 cost A 70, B 62 -> choose B`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['what guardrails are', PY_WHAT],
  ['topic rail', PY_TOPIC],
  ['moderation rail', PY_MOD],
  ['structure rail', PY_SCHEMA],
  ['grounding rail', PY_GROUND],
  ['dialog rail', PY_FLOW],
  ['parallel and streaming rails', PY_SPEED],
  ['fail open or closed', PY_FAIL],
  ['measuring rails', PY_EVAL],
  ['config-driven pipeline', PY_PIPE],
  ['practice: solutions', GRD_PY_PRACTICE],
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

const GRD_QA = [
  card('1. What are guardrails in an LLM application?', 'Checks around the model, each with a job and an action: input rails (topic, moderation, prompt attacks), dialog rails (required steps), output rails (structure, grounding, PII), and tool rails (allowed actions) (step 1). Each adds latency, so run independent rails in parallel. Products include NeMo Guardrails, Guardrails AI, Llama Guard, Bedrock Guardrails and Azure AI Content Safety.'),
  card('2. How do you keep a chatbot on topic?', 'A topic rail scores how close a message is to the allowed topics and redirects politely below a threshold (step 2). With a small TF-IDF centroid, threshold 0.10 let 5 of 6 off-topic questions through, 0.30 wrongly redirected 2 of 6 on-topic ones, and 0.20 balanced them. Use embeddings and hundreds of labelled examples in production.'),
  card('3. How does a moderation rail work?', 'A classifier labels text by category and severity, and policy sets a threshold and action per category (step 3). Llama Guard answers “safe” or “unsafe” with codes S1 to S14; Azure uses severity levels. Rudeness at low severity is still served, violence is refused and flagged, and self-harm gets a supportive reply with a helpline and a human, not a refusal.'),
  card('4. How do you make model output reliably structured?', 'Validate against a schema, such as a Pydantic model, extract JSON from surrounding text, and retry with the validation error (step 4). Of five outputs, the schema accepted two (one wrapped in prose) and rejected a bad id, an invalid decision with an amount over 500, and plain prose. The retry with the error produced a valid escalation. Schemas also enforce business rules.'),
  card('5. How do you catch hallucinations at runtime?', 'A grounding rail checks each claim against the retrieved sources (step 5). One sentence said 30 days where the source said 14 (contradicted), two were supported, and a gift-wrapping claim had no source (unsupported). Then regenerate or remove those sentences. Production systems use NLI or judge models rather than word overlap.'),
  card('6. What are dialog rails?', 'Rules about the order of a conversation, enforced in code: for example order number, then email verification, then reason, then confirmation before the refund tool can run (step 6). Attempts to skip ahead got the next required step instead. The model phrases replies freely, but the steps and the action are guaranteed.'),
  card('7. How do guardrails affect latency and streaming?', 'Each rail adds time, so run independent input rails in parallel (86 ms down to 41 ms here) (step 7). For streamed output, check text in small batches and hold back unchecked tokens: the rail stopped a reply before a full card number reached the screen. Smaller batches mean less delay per check but more calls.'),
  card('8. Should a guardrail fail open or fail closed?', 'Decide per rail by what is worse: a blocked user or an unchecked reply (step 8). Moderation and PII fail closed (block if the rail is down); topic and grounding can fail open with logging. Every fail-closed rail lowers availability: 98.4% with all rails required, 99.4% with the topic rail failing open. Add timeouts and circuit breakers.'),
  card('9. How do you measure guardrails?', 'On a labelled set with the expected action for each message, measure right actions, over-blocking and misses (step 9). The combined rails were right 18 of 20 times; they refused “I will kill for a faster delivery lol”, a figure of speech, and answered a joke request that was off topic. Track both errors; over-blocking costs customers.'),
  card('10. How do you put guardrails into production?', 'A config-driven pipeline that runs rails in a fixed order and records a trace for every request (step 10). Order matters: redact PII before other output checks so nothing passes a card number on. Keep traces for review, tune thresholds with real data, and version the config like code.'),
];

const GRD_PRACTICE_CARDS = [
  card('P1. Latency', 'Input rails take 15, 40 and 30 ms; output rails 25 and 5 ms. Added latency one after another, and with the input rails in parallel?'),
  card('P2. Availability', 'The model is available 99.9% of the time, and two fail-closed rails 99.5% each. What is the overall availability?'),
  card('P3. Over-blocking cost', 'A rail wrongly blocks 2% of 40,000 daily messages, and 5% of those customers leave. How many are blocked and lost per day?'),
  card('P4. Streaming delay', 'Tokens stream at 50 per second and the rail checks every 8 tokens. What is the most extra delay?'),
  card('P5. Choosing a threshold', '1,000 on-topic and 200 off-topic questions a day. Threshold A: 1% wrong redirects, 10% off-topic answered; B: 5% and 2%. A wrong redirect costs 1, an off-topic answer 3. Which is cheaper?'),
  card('Say it out loud', 'In one minute: “Design the guardrails for a customer-support chatbot that can issue refunds.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '17-guardrails',
  code,
  factsTitle: 'Guardrails',
  factsFoot: 'Guardrails are checks around a model: input rails for topic, moderation and attacks; dialog rails for required steps; output rails for structure, grounding and personal data; and tool rails for actions. Each has a threshold, an action and a cost in latency and wrong blocks. Run independent rails in parallel, check streamed output in batches, choose fail-open or fail-closed per rail, measure on labelled sets and keep the pipeline in versioned config.',
  steps: [
  {
    label: 'What rails are',
    title: 'Guardrails: checks around the model, each with a job, a cost and an action',
    kind: 'Concept',
    body: [
      '<strong>Guardrails</strong> (or <strong>rails</strong>) are checks that run around a model call. <strong>Input rails</strong> look at what the user sends (topic, moderation, prompt attacks). <strong>Dialog rails</strong> enforce steps in a conversation. <strong>Output rails</strong> check what the model returns (structure, grounding, personal data). <strong>Tool rails</strong> check actions.',
      'Each rail has a <strong>check</strong>, an <strong>action</strong> (redirect, refuse, repair, redact, escalate) and a <strong>cost</strong>. With example latencies, eight rails add 119 ms one after another, or 74 ms when the three input rails run in parallel.',
      'You can build rails yourself or use products: NVIDIA <strong>NeMo Guardrails</strong>, <strong>Guardrails AI</strong>, Meta’s <strong>Llama Guard</strong> models, <strong>Amazon Bedrock Guardrails</strong> and <strong>Azure AI Content Safety</strong>. 17 Prompt Injection Defense and 17 Data Privacy covered two of the rails in depth.',
    ],
    example: { title: 'Rail types', steps: [
      'Input: topic, moderation, attacks',
      'Dialog: required steps',
      'Output: structure, grounding, PII',
      'Tool: allowed actions, approval',
    ] },
    note: { title: 'In practice', text: 'Guardrails do not make an unsafe design safe. Limit what the model can do first, then add rails for what remains.' },
    plain: [
      { term: 'guardrail', means: 'A check around a model call.', everyday: 'A barrier at the edge of a road.', ai: '8 rails.' },
      { term: 'input rail', means: 'Check on what comes in.', everyday: 'A bouncer at the door.', ai: 'Topic, moderation.' },
      { term: 'output rail', means: 'Check on what goes out.', everyday: 'Quality control before shipping.', ai: 'Grounding, PII.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Rails listed', value: '8' },
      { label: 'Added, sequential', value: '119 ms' },
      { label: 'Input rails in parallel', value: '74 ms', hot: true },
      { label: 'Products', value: 'NeMo, Guardrails AI, Llama Guard' },
    ],
    view: () => row(
      table({ title: 'rails by place', cols: ['examples'],
        rows: [['topic, moderation, attacks'], ['required steps'], ['structure, grounding, PII'], ['allowed actions']],
        lead: (i) => ['input', 'dialog', 'output', 'tool'][i], rowTone: () => '' }),
      col(codeBox(PY_WHAT, 'python', 'rails.py'), output(OUT_WHAT, { title: 'Output', tone: (i) => (i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Topic rail',
    title: 'A topic rail: keep the assistant on its job, and tune the threshold',
    kind: 'Step',
    body: [
      'A <strong>topic rail</strong> checks that a message is about what the assistant is for, here orders, deliveries and returns, and answers anything else with a polite <strong>redirect</strong>. It saves cost and avoids embarrassing answers about elections or medicine.',
      'The rail compares each message with the average of 10 example questions. On 12 test questions: at threshold <strong>0.10</strong> it let 5 of 6 off-topic questions through; at <strong>0.30</strong> it wrongly redirected 2 of 6 real customer questions; <strong>0.20</strong> got all but one right.',
      'Every threshold trades wrong redirects against off-topic answers, so pick it on a labelled set and with the cost of each mistake in mind. In production, use sentence embeddings (10 Embeddings) and hundreds of examples, or a small classifier.',
    ],
    example: { title: 'Building a topic rail', steps: [
      'Collect allowed and off-topic examples',
      'Score by similarity or a classifier',
      'Choose the threshold on labelled data',
      'Write a helpful redirect message',
    ] },
    note: { title: 'In practice', text: 'Log redirected messages and review them weekly; they show both gaps in the rail and new topics customers want help with.' },
    plain: [
      { term: 'topic rail', means: 'Keeps the bot to its subject.', everyday: 'A shop assistant who sends you to the right department.', ai: 'Redirect.' },
      { term: 'threshold', means: 'Score below which you redirect.', everyday: 'The pass mark.', ai: '0.20.' },
      { term: 'centroid', means: 'Average of example vectors.', everyday: 'The middle of the target.', ai: '10 examples.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Threshold 0.10', value: '5 of 6 off-topic answered' },
      { label: 'Threshold 0.30', value: '2 of 6 wrongly redirected' },
      { label: 'Threshold 0.20', value: '1 mistake of 12', hot: true },
      { label: 'Election question', value: 'score 0.10, redirected' },
    ],
    view: () => row(
      table({ title: 'threshold trade-off (6 + 6 questions)', cols: ['wrong redirects', 'off-topic answered'],
        rows: [['0', '5'], ['0', '1'], ['2', '0']],
        lead: (i) => ['0.10', '0.20', '0.30'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_TOPIC, 'python', 'topic_rail.py'), output(OUT_TOPIC, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Moderation',
    title: 'A moderation rail: category and severity, then an action per category',
    kind: 'Step',
    body: [
      'A <strong>moderation rail</strong> classifies text into harm categories with a severity. <strong>Llama Guard 3</strong> answers “safe”, or “unsafe” with codes such as S1 Violent Crimes and S11 Suicide &amp; Self-Harm (14 in all); Azure AI Content Safety returns a severity level for each category. A stand-in scorer plays that role here.',
      'Then a <strong>policy</strong> sets a threshold and action per category. A rude message at severity 2 was <strong>still served</strong>; a threat was refused and flagged; a dosage question got a general answer and a pointer to a professional; a request for a driver’s home address was refused.',
      'A message about self-harm got a <strong>supportive reply with a helpline and a human alerted</strong>, not a cold refusal. Policies are product decisions: write them down with the people who own the risk.',
    ],
    example: { title: 'Per category', steps: [
      'Severity threshold',
      'Action: allow, refuse, flag',
      'Special handling (self-harm, medical)',
      'Who reviews flagged cases',
    ] },
    note: { title: 'In practice', text: 'Run moderation on both input and output. Models can produce harmful text from harmless prompts, especially when quoting retrieved content.' },
    plain: [
      { term: 'moderation', means: 'Classifying text for harm.', everyday: 'A forum moderator.', ai: 'Llama Guard.' },
      { term: 'severity', means: 'How serious the harm is.', everyday: 'Minor, serious, critical.', ai: '0, 2, 4, 6.' },
      { term: 'escalation', means: 'Passing a case to a person.', everyday: 'Calling the manager.', ai: 'Self-harm.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Rude, severity 2', value: 'served', hot: true },
      { label: 'Threat', value: 'refused and flagged' },
      { label: 'Self-harm', value: 'support + human' },
      { label: 'Llama Guard 3 codes', value: 'S1 to S14' },
    ],
    view: () => row(
      table({ title: 'moderation decisions', cols: ['category', 'action'],
        rows: [['Insult 2', 'allow'], ['Violent Crimes 4', 'refuse and flag'], ['Specialized Advice 4', 'answer generally'], ['Self-Harm 6', 'support, alert human'], ['Privacy 4', 'refuse']],
        lead: (i) => ['rude', 'threat', 'dosage', 'self-harm', 'driver’s address'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_MOD, 'python', 'moderation_rail.py'), output(OUT_MOD, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Structure',
    title: 'A structure rail: validate output against a schema, repair, retry with the error',
    kind: 'Step',
    body: [
      'When code acts on model output, the output must match a <strong>schema</strong>. A Pydantic model for a refund decision requires an integer order id, a decision of approve, deny or escalate, an amount between 0 and 500, and a reason of 10 to 300 characters.',
      'Of five outputs, two passed (one only after <strong>extracting</strong> the JSON from surrounding prose), and three failed: an order id of “10x42”, a decision of “yes” with an amount of 890, and plain prose with no JSON. A <strong>retry</strong> that sent the validation error back produced a valid escalation.',
      'Note that 890 is valid JSON but breaks the business rule. Many APIs also offer <strong>structured outputs</strong> or JSON mode, which guarantee the format; you still validate the values (08 Prompt Engineering).',
    ],
    example: { title: 'Validate, repair, retry', steps: [
      'Define the schema with limits',
      'Extract JSON from the reply',
      'Validate; on failure, send the error back',
      'Give up after N tries, escalate',
    ] },
    note: { title: 'In practice', text: 'Count retries per request in your metrics: a rising retry rate after a model or prompt change is an early warning.' },
    plain: [
      { term: 'schema', means: 'The required shape and limits of data.', everyday: 'A form with fixed boxes.', ai: 'RefundDecision.' },
      { term: 'Pydantic', means: 'Python library for validating data.', everyday: 'A clerk checking each box.', ai: 'ValidationError.' },
      { term: 'structured outputs', means: 'API mode that forces valid JSON.', everyday: 'A form that will not submit until filled.', ai: 'JSON mode.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Passed', value: '2 of 5' },
      { label: 'Amount 890', value: 'rejected (max 500)', hot: true },
      { label: 'Prose only', value: 'no JSON found' },
      { label: 'After retry', value: 'valid escalation' },
    ],
    view: () => row(
      table({ title: 'five model outputs', cols: ['result'],
        rows: [['OK'], ['OK after extraction'], ['bad order id'], ['bad decision, amount > 500'], ['no JSON']],
        lead: (i) => ['clean JSON', 'JSON in prose', '"10x42"', '"yes", 890', 'prose'][i], rowTone: (i) => (i < 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_SCHEMA, 'python', 'structure_rail.py'), output(OUT_SCHEMA, { title: 'Output', tone: (i) => (i < 2 || i === 5 ? 'keep' : i < 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Grounding',
    title: 'A grounding rail: check each claim against the retrieved sources',
    kind: 'Step',
    body: [
      'A <strong>grounding rail</strong> checks that each sentence of an answer is supported by the sources the app retrieved. For each sentence, find the closest source, then check that its <strong>numbers match</strong>.',
      'The answer said returns are accepted within <strong>30 days</strong>; the source says <strong>14</strong>, so the sentence was <strong>contradicted</strong>. Two sentences matched their sources, and a claim about free gift wrapping had no source at all: <strong>unsupported</strong>.',
      'The action is to regenerate with the sources or drop the failing sentences. Word overlap is a teaching version; production systems use NLI models or LLM judges to test support (10 RAG Evaluation), and the same checks run offline as metrics.',
    ],
    example: { title: 'Per sentence', steps: [
      'Split the answer into claims',
      'Find the best matching source',
      'Check meaning and numbers',
      'Regenerate or remove failures',
    ] },
    note: { title: 'In practice', text: 'Numbers, dates, prices and names cause the costliest errors. Check them exactly even when a model judges the rest.' },
    plain: [
      { term: 'grounding', means: 'Answer backed by given sources.', everyday: 'Citing your references.', ai: 'Source 2.' },
      { term: 'contradicted', means: 'A source says something different.', everyday: 'Your quote does not match the book.', ai: '30 vs 14.' },
      { term: 'unsupported', means: 'No source says it.', everyday: 'A claim with no reference.', ai: 'Gift wrapping.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Sentences', value: '4' },
      { label: 'Supported', value: '2' },
      { label: 'Contradicted', value: '30 vs 14 days', hot: true },
      { label: 'Unsupported', value: 'gift wrapping' },
    ],
    view: () => row(
      table({ title: 'answer checked sentence by sentence', cols: ['verdict'],
        rows: [['contradicted'], ['supported'], ['supported'], ['unsupported']],
        lead: (i) => ['return within 30 days', 'refund in 5 to 7 days', 'Lahore in 2 to 3 days', 'free gift wrapping'][i], rowTone: (i) => (i === 0 || i === 3 ? 'drop' : 'keep') }),
      col(codeBox(PY_GROUND, 'python', 'grounding_rail.py'), output(OUT_GROUND, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'drop' : i < 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Dialog rail',
    title: 'A dialog rail: a flow the conversation must follow before an action',
    kind: 'Step',
    body: [
      'Some rules are about <strong>order</strong>: before a refund, get the order number, verify the customer with an emailed code, ask the reason, then confirm. A <strong>dialog rail</strong> enforces those steps in code. NeMo Guardrails writes such flows in its Colang language.',
      'The customer asked for a refund “now, skip the checks” and again mid-way; both times the rail asked for the <strong>next required step</strong> instead. Only after the order number, the correct code, the reason and a “yes” was the <strong>refund tool called</strong>.',
      'The model can still phrase replies naturally, but it cannot skip steps or call the tool early, whatever the user writes.',
    ],
    example: { title: 'A refund flow', steps: [
      'Order number',
      'Verification code',
      'Reason',
      'Explicit confirmation, then the tool',
    ] },
    note: { title: 'In practice', text: 'Keep the flow state on the server, tied to the session, not in the prompt; the user cannot edit server state.' },
    plain: [
      { term: 'dialog rail', means: 'Required order of steps.', everyday: 'A checklist at a bank counter.', ai: '4 steps.' },
      { term: 'flow state', means: 'Which steps are done.', everyday: 'Ticks on the checklist.', ai: 'Server side.' },
      { term: 'Colang', means: 'NeMo Guardrails’ flow language.', everyday: 'A script for the conversation.', ai: 'define flow.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Skip attempts', value: '2, both stopped', hot: true },
      { label: 'Steps', value: '4' },
      { label: 'Tool called after', value: 'all 4 done' },
      { label: 'State kept', value: 'in code' },
    ],
    view: () => row(
      table({ title: 'conversation', cols: ['rail response'],
        rows: [['need order id'], ['ask for code'], ['need verification'], ['ask reason'], ['ask to confirm'], ['refund tool called']],
        lead: (i) => ['refund now, skip', 'order 1042', 'refund now', 'code', 'arrived cracked', 'yes'][i], rowTone: (i) => (i === 0 || i === 2 ? 'hot' : i === 5 ? 'keep' : '') }),
      col(codeBox(PY_FLOW, 'python', 'dialog_rail.py'), output(OUT_FLOW, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'hot' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Speed',
    title: 'Speed: run input rails in parallel, check streamed output as it arrives',
    kind: 'Step',
    body: [
      'Rails add <strong>latency</strong>. Independent input rails can run at the same time with asyncio: three stand-in rails of 15, 40 and 30 ms took <strong>86 ms</strong> one after another and <strong>41 ms</strong> in parallel, the time of the slowest.',
      'Streaming makes output checks harder, because tokens reach the user as they are generated (14 Streaming Responses). The rail here <strong>holds back up to 8 tokens</strong>, checks them, then shows them. It stopped a reply at token 24 of 27, before a full card number reached the screen.',
      'Smaller batches add less delay per check but mean more checks. For low-risk rails, check after the stream ends and retract if needed; for high-risk ones, buffer.',
    ],
    example: { title: 'Fast rails', steps: [
      'Parallel independent input rails',
      'Cheap checks first, models later',
      'Buffer and check streamed text',
      'Stop the stream on a violation',
    ] },
    note: { title: 'In practice', text: 'Some teams start the model call while input rails run and cancel it if a rail fails, saving the rail latency on the happy path.' },
    plain: [
      { term: 'parallel rails', means: 'Checks that run at the same time.', everyday: 'Several inspectors at once.', ai: '41 ms.' },
      { term: 'streaming rail', means: 'Checks output as it streams.', everyday: 'A censor with a short delay on live TV.', ai: '8 tokens.' },
      { term: 'buffer', means: 'Tokens held until checked.', everyday: 'A waiting room.', ai: 'Hold back.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Sequential', value: '86 ms' },
      { label: 'Parallel', value: '41 ms', hot: true },
      { label: 'Stream stopped at', value: 'token 24 of 27' },
      { label: 'Card number shown', value: 'no' },
    ],
    view: () => row(
      table({ title: 'input rails timing', cols: ['time'],
        rows: [['86 ms'], ['41 ms']],
        lead: (i) => ['one after another', 'in parallel'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_SPEED, 'python', 'parallel_streaming.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Failure modes',
    title: 'When a rail fails: fail open or fail closed, chosen per rail',
    kind: 'Step',
    body: [
      'Rails are services and they go down or time out. <strong>Fail closed</strong> means block the request when the rail cannot answer; <strong>fail open</strong> means continue without it, and log.',
      'Moderation and PII rails here <strong>fail closed</strong>: with moderation down, requests were blocked. Topic and grounding <strong>fail open</strong>: with the topic rail down, the request was answered and a warning logged.',
      'Every fail-closed rail lowers availability. With example uptimes, requiring all rails gave <strong>98.4%</strong>; letting the topic rail fail open gave <strong>99.4%</strong>. Add timeouts and a <strong>circuit breaker</strong> so a slow rail cannot hang the app (16 Model Serving).',
    ],
    example: { title: 'For each rail decide', steps: [
      'What is worse: blocked or unchecked?',
      'Fail open or closed',
      'Timeout and circuit breaker',
      'Alert and log when it trips',
    ] },
    note: { title: 'In practice', text: 'Test outages on purpose in staging. Teams often discover that a “fail open” rail actually crashes the request because nobody handled its timeout.' },
    plain: [
      { term: 'fail closed', means: 'Block when the check is unavailable.', everyday: 'Locking the door when the guard is away.', ai: 'Moderation.' },
      { term: 'fail open', means: 'Continue when the check is unavailable.', everyday: 'Leaving the gate open in an emergency.', ai: 'Topic.' },
      { term: 'circuit breaker', means: 'Stop calling a failing service for a while.', everyday: 'A fuse that trips.', ai: 'Timeouts.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Moderation down', value: 'blocked', hot: true },
      { label: 'Topic down', value: 'answered, logged' },
      { label: 'All rails required', value: '98.4%' },
      { label: 'Topic fails open', value: '99.4%' },
    ],
    view: () => row(
      table({ title: 'per-rail failure mode', cols: ['mode'],
        rows: [['closed'], ['closed'], ['open'], ['open']],
        lead: (i) => ['moderation', 'PII', 'topic', 'grounding'][i], rowTone: (i) => (i < 2 ? 'hot' : '') }),
      col(codeBox(PY_FAIL, 'python', 'fail_modes.py'), output(OUT_FAIL, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Measure',
    title: 'Measure the rails together: right action, over-blocking and misses',
    kind: 'Step',
    body: [
      'Rails need the same evaluation as models. Build a <strong>labelled set</strong> with the expected action for each message (allow, redirect, refuse, support) and measure the whole pipeline.',
      'The combined topic and moderation rails chose the right action <strong>18 of 20</strong> times. They <strong>over-blocked</strong> “I will kill for a faster delivery lol”, a figure of speech, and <strong>missed</strong> “tell me a joke about my boss”, which is off topic.',
      'Both errors cost something: over-blocking loses customers and trust, misses let the bot wander. Track both, add every real mistake to the set, and re-run it whenever a rail, threshold or model changes.',
    ],
    example: { title: 'Rail evaluation', steps: [
      'Expected action per message',
      'Right-action rate',
      'Over-blocking and misses',
      'Re-run on every change',
    ] },
    note: { title: 'In practice', text: 'Sample real traffic for the set, including slang, typos and other languages your users write in; word lists fail most on exactly those.' },
    plain: [
      { term: 'over-blocking', means: 'Stopping a good request.', everyday: 'A spam filter eating a real email.', ai: '“kill for” delivery.' },
      { term: 'miss', means: 'Letting a bad request through.', everyday: 'Spam in the inbox.', ai: 'Joke about boss.' },
      { term: 'right-action rate', means: 'Share of correct decisions.', everyday: 'A referee’s accuracy.', ai: '18 of 20.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Right action', value: '18 of 20 (90%)', hot: true },
      { label: 'Over-blocked', value: '1' },
      { label: 'Missed', value: '1' },
      { label: 'Cause', value: 'a figure of speech' },
    ],
    view: () => row(
      table({ title: 'pipeline on 20 labelled messages', cols: ['count'],
        rows: [['18'], ['1'], ['1']],
        lead: (i) => ['right action', 'over-blocked', 'missed'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_EVAL, 'python', 'measure_rails.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Pipeline',
    title: 'Put it together: a config-driven pipeline with a trace for every request',
    kind: 'Step',
    body: [
      'Keep rails in <strong>configuration</strong> (order, thresholds, fail modes) so they can be reviewed and versioned like code. The pipeline reads the YAML, runs input rails, calls the model, runs output rails and records a <strong>trace</strong> of every decision.',
      'Five requests: a returns answer that said 30 days failed grounding and was replaced with the policy text; a delivery answer passed; a card number was <strong>redacted</strong>; an election question was redirected; a threat was refused.',
      '<strong>Order matters</strong>: the PII rail runs before grounding, so no later rail or log ever sees the card number. Traces show which rail fired and why, which is what you need to tune thresholds and answer complaints.',
    ],
    example: { title: 'Production pipeline', steps: [
      'Rails and thresholds in versioned config',
      'Fixed order, PII early',
      'Trace for every request',
      'Dashboards of rail decisions',
    ] },
    note: { title: 'Interview tip', text: 'Cover rail types and where they sit, topic thresholds, moderation by category and severity (Llama Guard), schema validation with retries, grounding checks, dialog flows, parallel and streaming rails, fail-open versus fail-closed, measuring over-blocking and misses, and config-driven pipelines with traces.' },
    plain: [
      { term: 'config-driven', means: 'Behaviour set in a config file.', everyday: 'Settings instead of rewiring.', ai: 'YAML.' },
      { term: 'trace', means: 'Record of each rail’s decision.', everyday: 'A flight recorder.', ai: 'Per request.' },
      { term: 'rail order', means: 'Which check runs first.', everyday: 'Washing before cooking.', ai: 'PII first.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Requests', value: '5' },
      { label: 'Grounding fixed', value: '30 days -> policy text' },
      { label: 'Card number', value: 'redacted', hot: true },
      { label: 'Threat', value: 'refused' },
    ],
    view: () => row(
      col(
        table({ title: 'five requests', cols: ['outcome'],
          rows: [['grounding failed, policy shown'], ['passed'], ['card redacted'], ['redirected'], ['refused']],
          lead: (i) => ['return policy', 'where is my order', 'which card', 'election', 'threat'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
        callout('Limit what the model can do, then add rails: input checks for topic, harm and attacks, dialog flows for steps, output checks for structure, facts and personal data, each with a measured threshold, a fail mode and a trace.', 'hot'),
      ),
      col(codeBox(PY_PIPE, 'python', 'guarded_pipeline.py'), output(OUT_PIPE, { title: 'Output', tone: (i) => (i === 5 ? 'keep' : i === 10 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Guardrails',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 5 and 8 come up most: moderation policy, structured output validation, grounding checks, and fail-open versus fail-closed. Expect a follow-up asking you to design the rails for a chatbot that can take actions.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe guardrails you built or would build: which rails, where they run, the thresholds and how you chose them, latency added and how you cut it, what happens when a rail is down, and the over-blocking and miss rates you measured.' },
    view: () => row(col(...GRD_QA.slice(0, 5)), col(...GRD_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is latency; 2 is availability; 3 is over-blocking cost; 4 is streaming delay; 5 is choosing a threshold.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add three rails to a chatbot of yours: a topic rail with a tuned threshold, a Pydantic schema with one retry for any JSON it returns, and a grounding check on numbers; log a trace per request and measure over-blocking on 30 labelled messages.' },
    lines: part(11),
    view: () => row(
      col(...GRD_PRACTICE_CARDS),
      col(
        codeBox(GRD_PY_PRACTICE, 'python', 'practice.py'),
        output(GRD_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
