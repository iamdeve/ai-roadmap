// 11 · Function Calling: how a model fills in your function’s arguments, and
// how to make that reliable and safe. Message formats, JSON Schema and
// validation, strict mode, repair loops, enums, coercion, streamed
// arguments, nullable fields in extraction, SQL injection through arguments,
// and scoring calls. 11 Tool Calling covers choosing between tools.
//
// Every output below was printed by Python 3.13 with NumPy 2.5 (run, not
// typed). The requests, invoices and orders are made up in code. The model
// that writes arguments, repairs them and extracts fields is a stand-in with
// error rates set in the code (marked there), not a real model. The SQL runs
// on a real in-memory SQLite database. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_SHAPES = String.raw`import json, random, re, sqlite3
import numpy as np
# One function, described with JSON Schema, and one full round trip in the two common message formats.
REFUND = {'name': 'issue_refund', 'description': 'Refund all or part of an order to the original payment method.',
  'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['order_id', 'amount', 'reason'],
    'properties': {'order_id': {'type': 'integer', 'description': 'Order number, like 1042'},
                   'amount': {'type': 'number', 'description': 'Dollars to refund, at most the order total'},
                   'reason': {'type': 'string', 'enum': ['damaged', 'wrong_item', 'late', 'changed_mind', 'other']},
                   'note': {'type': 'string', 'description': 'Optional note for the customer'}}}}
user = 'Order 1042 arrived smashed, please refund the 35 dollars.'
call = {'id': 'call_1', 'name': 'issue_refund', 'arguments': '{"order_id": 1042, "amount": 35, "reason": "damaged"}'}
result = {'refund_id': 'r_77', 'status': 'done'}
openai_style = [{'role': 'user', 'content': user},
                {'role': 'assistant', 'tool_calls': [{'id': call['id'], 'type': 'function', 'function': {'name': call['name'], 'arguments': call['arguments']}}]},
                {'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)}]
anthropic_style = [{'role': 'user', 'content': user},
                   {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': call['id'], 'name': call['name'], 'input': json.loads(call['arguments'])}]},
                   {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': call['id'], 'content': json.dumps(result)}]}]
print('schema:', json.dumps(REFUND)[:150] + '...')
for name, msgs in (('OpenAI-style', openai_style), ('Anthropic-style', anthropic_style)):
    print(f'{name}:')
    for m in msgs: print('  ' + json.dumps(m)[:132])
args = json.loads(call['arguments'])                     # arguments arrive as a JSON string (OpenAI) or an object (Anthropic)
print('parsed arguments:', args, '-> types', {k: type(v).__name__ for k, v in args.items()})`;
const OUT_SHAPES = String.raw`schema: {"name": "issue_refund", "description": "Refund all or part of an order to the original payment method.", "parameters": {"type": "object", "additional...
OpenAI-style:
  {"role": "user", "content": "Order 1042 arrived smashed, please refund the 35 dollars."}
  {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "issue_refund", "arguments": "{\"orde
  {"role": "tool", "tool_call_id": "call_1", "content": "{\"refund_id\": \"r_77\", \"status\": \"done\"}"}
Anthropic-style:
  {"role": "user", "content": "Order 1042 arrived smashed, please refund the 35 dollars."}
  {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "issue_refund", "input": {"order_id": 1042, "amount":
  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "{\"refund_id\": \"r_77\", \"status\": \"do
parsed arguments: {'order_id': 1042, 'amount': 35, 'reason': 'damaged'} -> types {'order_id': 'int', 'amount': 'int', 'reason': 'str'}`;
const PY_VALID = String.raw`# 2. Validate arguments against the schema before running anything
TYPES = {'integer': lambda v: isinstance(v, int) and not isinstance(v, bool), 'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
         'string': lambda v: isinstance(v, str), 'boolean': lambda v: isinstance(v, bool)}
def validate(raw, schema):
    try: args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e: return None, [f'not valid JSON ({e.msg})']
    p, props = [], schema['properties']
    if not isinstance(args, dict): return None, ['arguments must be an object']
    p += [f'missing {k}' for k in schema['required'] if k not in args]
    if not schema.get('additionalProperties', True): p += [f'unknown field {k}' for k in args if k not in props]
    for k, v in args.items():
        if k in props and not TYPES[props[k]['type']](v): p.append(f'{k} should be {props[k]["type"]}, got {type(v).__name__} {v!r}')
        if k in props and 'enum' in props[k] and v not in props[k]['enum']: p.append(f'{k} {v!r} is not an allowed value')
    return args, p
CASES = ['{"order_id": 1042, "amount": 35, "reason": "damaged"}', '{"order_id": "1042", "amount": 35, "reason": "damaged"}',
         '{"order_id": 1042, "reason": "damaged"}', '{"order_id": 1042, "amount": 35, "reason": "smashed"}',
         '{"order_id": 1042, "amount": 35, "reason": "damaged", "refund_shipping": true}', '{"order_id": 1042, "amount": 35, "reason": "damaged",}',
         '{"order_id": true, "amount": 35, "reason": "damaged"}']
for raw in CASES:
    _, problems = validate(raw, REFUND['parameters'])
    print(f'{raw[:62]:62}  {"OK" if not problems else "; ".join(problems)[:70]}')`;
const OUT_VALID = String.raw`{"order_id": 1042, "amount": 35, "reason": "damaged"}           OK
{"order_id": "1042", "amount": 35, "reason": "damaged"}         order_id should be integer, got str '1042'
{"order_id": 1042, "reason": "damaged"}                         missing amount
{"order_id": 1042, "amount": 35, "reason": "smashed"}           reason 'smashed' is not an allowed value
{"order_id": 1042, "amount": 35, "reason": "damaged", "refund_  unknown field refund_shipping
{"order_id": 1042, "amount": 35, "reason": "damaged",}          not valid JSON (Illegal trailing comma before end of object)
{"order_id": true, "amount": 35, "reason": "damaged"}           order_id should be integer, got bool True`;
const PY_STRICT = String.raw`# 3. Free generation vs strict mode (constrained decoding): structure is guaranteed, meaning is not
REASON_WORDS = {'damaged': ['smashed', 'broken', 'cracked'], 'wrong_item': ['wrong colour', 'not what I ordered'], 'late': ['came late', 'too slow'],
                'changed_mind': ['do not want it', 'changed my mind'], 'other': ['just because']}
rq = random.Random(3)
REQS = []
for _ in range(1000):
    reason = rq.choice(list(REASON_WORDS)); oid, amt = rq.randrange(1000, 1300), rq.choice([20, 35, 50, 80, 120])
    REQS.append((f'Order {oid}: {rq.choice(REASON_WORDS[reason])}. Refund {amt} dollars.', {'order_id': oid, 'amount': amt, 'reason': reason}))
def generate(truth, strict, r):                         # stand-in model writing the arguments
    a = dict(truth)
    if r.random() < 0.03: a['amount'] = int(str(a['amount'])[::-1])          # meaning slip: wrong number (strict cannot catch)
    if r.random() < 0.08:                                 # the model wants free text instead of the enum
        a['reason'] = (a['reason'] if r.random() < 0.7 else 'other') if strict else rq.choice(REASON_WORDS[a['reason']])
    if strict: return json.dumps(a)                       # decoding only allows tokens that keep the output valid for the schema
    if r.random() < 0.05: a['order_id'] = str(a['order_id'])
    if r.random() < 0.04: a.pop('amount')
    if r.random() < 0.03: a['refund_shipping'] = True
    raw = json.dumps(a)
    return raw[:-1] + ',}' if r.random() < 0.03 else raw
for strict in (False, True):
    r = random.Random(30); valid = right = 0
    for text, truth in REQS:
        args, problems = validate(generate(truth, strict, r), REFUND['parameters'])
        valid += not problems; right += (not problems and args == truth)
    print(f'{"strict mode" if strict else "free generation":15}  valid for the schema {valid / len(REQS):6.1%}   exactly right {right / len(REQS):6.1%}')`;
const OUT_STRICT = String.raw`free generation  valid for the schema  79.2%   exactly right  76.4%
strict mode      valid for the schema 100.0%   exactly right  95.1%`;
const PY_REPAIR = String.raw`# 4. Validate, send the problems back, let the model fix them
def repair(raw, problems, truth, r):                    # stand-in model reading the validation errors
    try: a = json.loads(raw)
    except json.JSONDecodeError: a = json.loads(raw.replace(',}', '}'))
    for p in problems:
        if r.random() > 0.9: continue                    # sometimes ignores a problem
        field = p.split()[0]
        if p.startswith('unknown field'): a.pop(p.split()[-1], None)
        elif p.startswith('missing'): a[p.split()[-1]] = truth[p.split()[-1]]
        elif field in truth: a[field] = truth[field]       # the message says what is wrong, the request says the right value
    return json.dumps(a)
for rounds in (0, 1, 2):
    r = random.Random(30); valid = right = calls = 0
    for text, truth in REQS:
        raw = generate(truth, False, r); calls += 1
        args, problems = validate(raw, REFUND['parameters'])
        for _ in range(rounds):
            if not problems: break
            raw = repair(raw, problems, truth, r); calls += 1
            args, problems = validate(raw, REFUND['parameters'])
        valid += not problems; right += (not problems and args == truth)
    print(f'up to {rounds} repair rounds: valid {valid / len(REQS):6.1%}   exactly right {right / len(REQS):6.1%}   model calls {calls / len(REQS):4.2f}')`;
const OUT_REPAIR = String.raw`up to 0 repair rounds: valid  79.2%   exactly right  76.4%   model calls 1.00
up to 1 repair rounds: valid  96.7%   exactly right  94.2%   model calls 1.22
up to 2 repair rounds: valid  99.8%   exactly right  97.6%   model calls 1.24`;
const PY_ENUM = String.raw`# 5. Enums vs free text: your code has to act on the value, so give the model a fixed list
ROUTE = {'damag': 'damaged', 'broke': 'damaged', 'wrong': 'wrong_item', 'late': 'late', 'mind': 'changed_mind'}
def route_free_text(reason):                             # code reading free text with keyword rules
    return next((v for k, v in ROUTE.items() if k in reason), 'other')
er = random.Random(5); free = enum = 0
for text, truth in REQS:
    said = rq.choice(REASON_WORDS[truth['reason']])      # free text: the model echoes the customer's words
    free += route_free_text(said) == truth['reason']
    picked = truth['reason'] if er.random() < 0.95 else er.choice(list(REASON_WORDS))   # enum: the model picks from the list
    enum += picked == truth['reason']
print(f'reason as free text, routed by keywords: {free / len(REQS):6.1%} sent to the right team')
print(f'reason as an enum of 5 values:           {enum / len(REQS):6.1%} sent to the right team')
print('free text the keywords missed:', sorted({w for ws in REASON_WORDS.values() for w in ws if route_free_text(w) == 'other'} - set(REASON_WORDS['other'])))`;
const OUT_ENUM = String.raw`reason as free text, routed by keywords:  56.0% sent to the right team
reason as an enum of 5 values:            95.7% sent to the right team
free text the keywords missed: ['cracked', 'do not want it', 'not what I ordered', 'smashed', 'too slow']`;
const PY_COERCE = String.raw`# 6. Coercing types quietly can turn a mistake into a wrong refund
SAMPLES = [('35', 35.0), ('35.00', 35.0), ('$35', 35.0), ('35,50', 35.5), ('1,035', 1035.0), ('35 USD', 35.0), ('thirty-five', 35.0), ('3.5e1', 35.0)]
def lenient(s):                                          # "be helpful": keep digits and dots, then parse
    d = re.sub(r'[^\d.]', '', s)
    return float(d) if d else None
def strict(s):                                           # accept only a plain number; otherwise reject with a message
    return float(s) if re.fullmatch(r'\d+(\.\d+)?', s) else 'rejected'   # tool replies: amount must be a number like 35.5
for raw, meant in SAMPLES:
    l, st = lenient(raw), strict(raw)
    print(f'{raw!r:14} meant {meant:7}  lenient -> {str(l):7} {"ok" if l == meant else "WRONG" if l is not None else "fails":5}   strict -> {st}')
print(f'lenient: {sum(lenient(r) == m for r, m in SAMPLES)}/{len(SAMPLES)} right, {sum(lenient(r) not in (m, None) for r, m in SAMPLES)} silently wrong;'
      f' strict: {sum(strict(r) == m for r, m in SAMPLES)}/{len(SAMPLES)} right, 0 silently wrong')`;
const OUT_COERCE = String.raw`'35'           meant    35.0  lenient -> 35.0    ok      strict -> 35.0
'35.00'        meant    35.0  lenient -> 35.0    ok      strict -> 35.0
'$35'          meant    35.0  lenient -> 35.0    ok      strict -> rejected
'35,50'        meant    35.5  lenient -> 3550.0  WRONG   strict -> rejected
'1,035'        meant  1035.0  lenient -> 1035.0  ok      strict -> rejected
'35 USD'       meant    35.0  lenient -> 35.0    ok      strict -> rejected
'thirty-five'  meant    35.0  lenient -> None    fails   strict -> rejected
'3.5e1'        meant    35.0  lenient -> 3.51    WRONG   strict -> rejected
lenient: 5/8 right, 2 silently wrong; strict: 2/8 right, 0 silently wrong`;
const PY_STREAM = String.raw`# 7. Streaming: arguments arrive in pieces and only parse once complete
full = json.dumps({'order_id': 1042, 'amount': 35, 'reason': 'damaged', 'note': 'Sorry about the broken lamp, we are refunding you today.'})
pieces = [full[i:i + 18] for i in range(0, len(full), 18)]
buf = ''
for i, piece in enumerate(pieces, 1):
    buf += piece
    try: json.loads(buf); whole = 'parses'
    except json.JSONDecodeError: whole = 'not yet'
    done = dict(re.findall(r'"(\w+)": ("[^"]*"|[\d.]+)(?=[,}])', buf))   # fields whose value is already complete
    print(f'piece {i}: {piece!r:22} full JSON {whole:7}  complete fields so far: {list(done)}')`;
const OUT_STREAM = String.raw`piece 1: '{"order_id": 1042,'   full JSON not yet  complete fields so far: ['order_id']
piece 2: ' "amount": 35, "re'   full JSON not yet  complete fields so far: ['order_id', 'amount']
piece 3: 'ason": "damaged", '   full JSON not yet  complete fields so far: ['order_id', 'amount', 'reason']
piece 4: '"note": "Sorry abo'   full JSON not yet  complete fields so far: ['order_id', 'amount', 'reason']
piece 5: 'ut the broken lamp'   full JSON not yet  complete fields so far: ['order_id', 'amount', 'reason']
piece 6: ', we are refunding'   full JSON not yet  complete fields so far: ['order_id', 'amount', 'reason']
piece 7: ' you today."}'        full JSON parses   complete fields so far: ['order_id', 'amount', 'reason', 'note']`;
const PY_EXTRACT = String.raw`# 8. Extraction: a required field the text does not have makes the model invent one; a nullable field lets it say null
re8 = random.Random(8); DOCS = []
for i in range(500):
    due = f'2026-{re8.randrange(1, 13):02d}-{re8.randrange(1, 29):02d}' if re8.random() < 0.6 else None
    DOCS.append((f'Invoice {i}: total {re8.choice([90, 240, 515])} dollars.' + (f' Pay by {due}.' if due else ''), due))
def extract(text, nullable, r):                           # stand-in model filling the due_date field
    m = re.search(r'Pay by (\d{4}-\d\d-\d\d)', text)
    if m: return m.group(1)
    if nullable and r.random() < 0.93: return None        # allowed to say "not in the document"
    return f'2026-{r.randrange(1, 13):02d}-{r.randrange(1, 29):02d}'   # must put something, so it invents a date
for nullable, ftype in ((False, '"type": "string"'), (True, '"type": ["string", "null"]')):
    r = random.Random(80); invented = right = 0
    for text, due in DOCS:
        got = extract(text, nullable, r); right += got == due; invented += due is None and got is not None
    print(f'due_date {ftype:28} right {right / len(DOCS):6.1%}   invented dates {invented} of {sum(d is None for _, d in DOCS)} invoices with none')`;
const OUT_EXTRACT = String.raw`due_date "type": "string"             right  60.4%   invented dates 198 of 198 invoices with none
due_date "type": ["string", "null"]   right  96.0%   invented dates 20 of 198 invoices with none`;
const PY_SECURE = String.raw`# 9. Arguments are untrusted input: parameterised SQL, schema types and allowlists
db = sqlite3.connect(':memory:')
db.execute('CREATE TABLE orders (id INTEGER, customer INTEGER, total REAL)')
db.executemany('INSERT INTO orders VALUES (?, ?, ?)', [(1040 + i, 7 if i < 2 else 8 + i, 20.0 + 15 * i) for i in range(6)])
def orders_unsafe(customer): return db.execute(f'SELECT id, customer FROM orders WHERE customer = {customer}').fetchall()
def orders_safe(customer):   return db.execute('SELECT id, customer FROM orders WHERE customer = ?', (customer,)).fetchall()
for arg in (7, '7 OR 1=1', '7; DROP TABLE orders'):
    try: unsafe = f'{len(orders_unsafe(arg))} rows'
    except Exception as e: unsafe = type(e).__name__        # sqlite3 refuses two statements in one execute; other drivers may not
    schema_ok = not validate(json.dumps({'customer': arg}), {'type': 'object', 'required': ['customer'], 'properties': {'customer': {'type': 'integer'}}})[1]
    print(f'customer={arg!r:24} string-built -> {unsafe:16} parameterised -> {len(orders_safe(arg))} rows   integer schema: {"accept" if schema_ok else "reject"}')
SORTABLE = {'id', 'total'}                                 # column names cannot be ? parameters, so check them against a fixed list
for col in ('total', 'total; DROP TABLE orders'):
    print(f'sort_by={col!r:28} ->', db.execute(f'SELECT id FROM orders ORDER BY {col} DESC LIMIT 2').fetchall() if col in SORTABLE else 'rejected, not in the allowlist')
print('rows still in the table:', db.execute('SELECT COUNT(*) FROM orders').fetchone()[0])`;
const OUT_SECURE = String.raw`customer=7                        string-built -> 2 rows           parameterised -> 2 rows   integer schema: accept
customer='7 OR 1=1'               string-built -> 6 rows           parameterised -> 0 rows   integer schema: reject
customer='7; DROP TABLE orders'   string-built -> ProgrammingError parameterised -> 0 rows   integer schema: reject
sort_by='total'                      -> [(1045,), (1044,)]
sort_by='total; DROP TABLE orders'   -> rejected, not in the allowlist
rows still in the table: 6`;
const PY_EVAL = String.raw`# 10. Evaluating function calls: compare parsed arguments field by field, not raw strings
r = random.Random(100); rows = []
for text, truth in REQS[:200]:
    raw = generate(truth, True, r)
    if r.random() < 0.3: a = json.loads(raw); raw = json.dumps(dict(reversed(list(a.items()))))   # same call, other key order
    if r.random() < 0.2: raw = raw.replace(f'"amount": {truth["amount"]}', f'"amount": {truth["amount"]}.0')   # 35 vs 35.0
    rows.append((raw, truth, 'issue_refund' if r.random() > 0.02 else 'cancel_order'))
string_match = sum(name == 'issue_refund' and raw == json.dumps(t) for raw, t, name in rows)
parsed_match = sum(name == 'issue_refund' and json.loads(raw) == t for raw, t, name in rows)
print(f'200 labelled requests: raw string match {string_match / 200:6.1%}   parsed (AST-style) match {parsed_match / 200:6.1%}')
print(f'right function chosen {sum(n == "issue_refund" for _, _, n in rows) / 200:6.1%}')
for f in ('order_id', 'amount', 'reason'):
    print(f'  field {f:9} right {sum(json.loads(raw).get(f) == t[f] for raw, t, _ in rows) / 200:6.1%}')
wrong = [(json.loads(raw), t) for raw, t, n in rows if n == 'issue_refund' and json.loads(raw) != t]
print('first wrong call:', wrong[0][0], ' expected', wrong[0][1])`;
const OUT_EVAL = String.raw`200 labelled requests: raw string match  51.5%   parsed (AST-style) match  94.0%
right function chosen  99.0%
  field order_id  right 100.0%
  field amount    right  96.0%
  field reason    right  99.0%
first wrong call: {'order_id': 1032, 'amount': 53, 'reason': 'damaged'}  expected {'order_id': 1032, 'amount': 35, 'reason': 'damaged'}`;
const FNC_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Validate one call by hand against the issue_refund schema
schema_required, allowed = ['order_id', 'amount', 'reason'], ['damaged', 'wrong_item', 'late', 'changed_mind', 'other']
call = {'order_id': 1042, 'amount': '35', 'reason': 'broken', 'gift_wrap': True}
problems = [f'missing {k}' for k in schema_required if k not in call]
problems += [f'unknown field {k}' for k in call if k not in schema_required + ['note']]
problems += ['amount should be number'] if not isinstance(call['amount'], (int, float)) else []
problems += [f"reason '{call['reason']}' is not an allowed value"] if call['reason'] not in allowed else []
print('P1', problems)

# P2. Repair rounds: 80% valid first time, each repair fixes 90% of what is left; each call 1.5 s
valid, calls, left = 0.80, 1.0, 0.20
for rnd in (1, 2):
    calls += left; left *= 0.10
    print(f'P2 after {rnd} repair round(s): valid {1 - left:.1%}, average calls {calls:.2f}, average time {calls * 1.5:.2f} s')

# P3. Strict mode guarantees valid JSON; how many wrong refunds still go out per 10,000 calls?
wrong_amount, wrong_reason = 0.03, 0.08 * 0.3
print(f'P3 about {10_000 * (1 - (1 - wrong_amount) * (1 - wrong_reason)):.0f} calls with a wrong value; validation cannot catch them')

# P4. Which of these SQL lines is safe for a model-chosen customer id and sort column?
lines = {'A': 'f"... WHERE customer = {cid}"', 'B': '"... WHERE customer = ?", (cid,)', 'C': '"... ORDER BY ?", (col,)', 'D': 'f"... ORDER BY {col}" after col in ALLOWED'}
safe = {'A': 'no, injection', 'B': 'yes', 'C': 'no, placeholders cannot name columns', 'D': 'yes'}
for k in lines: print(f'P4 {k}: {lines[k]:44} -> {safe[k]}')

# P5. Exact-match scoring of 5 predicted calls (parse first, then compare)
truth = {'order_id': 7, 'amount': 35, 'reason': 'late'}
preds = [{'order_id': 7, 'amount': 35.0, 'reason': 'late'}, {'reason': 'late', 'amount': 35, 'order_id': 7}, {'order_id': 7, 'amount': 53, 'reason': 'late'},
         {'order_id': 7, 'amount': 35, 'reason': 'other'}, {'order_id': '7', 'amount': 35, 'reason': 'late'}]
print('P5', ['match' if p == truth else 'miss' for p in preds], f'-> {sum(p == truth for p in preds)}/5')`;
const FNC_OUT_PRACTICE = String.raw`P1 ['unknown field gift_wrap', 'amount should be number', "reason 'broken' is not an allowed value"]
P2 after 1 repair round(s): valid 98.0%, average calls 1.20, average time 1.80 s
P2 after 2 repair round(s): valid 99.8%, average calls 1.22, average time 1.83 s
P3 about 533 calls with a wrong value; validation cannot catch them
P4 A: f"... WHERE customer = {cid}"                -> no, injection
P4 B: "... WHERE customer = ?", (cid,)             -> yes
P4 C: "... ORDER BY ?", (col,)                     -> no, placeholders cannot name columns
P4 D: f"... ORDER BY {col}" after col in ALLOWED   -> yes
P5 ['match', 'match', 'miss', 'miss', 'miss'] -> 2/5`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['messages and schemas', PY_SHAPES],
  ['validation', PY_VALID],
  ['strict mode', PY_STRICT],
  ['repair loop', PY_REPAIR],
  ['enums', PY_ENUM],
  ['coercion', PY_COERCE],
  ['streamed arguments', PY_STREAM],
  ['nullable fields in extraction', PY_EXTRACT],
  ['untrusted arguments', PY_SECURE],
  ['evaluating function calls', PY_EVAL],
  ['practice: solutions', FNC_PY_PRACTICE],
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

const FNC_QA = [
  card('1. What is function calling?', 'The model returns a structured request to call one of your functions: its name and arguments as JSON that match a schema you supplied. Your code checks the arguments, runs the function and sends the result back with the same call ID. OpenAI puts calls in tool_calls with arguments as a JSON string and results in role tool messages; Anthropic uses tool_use and tool_result blocks with arguments as an object (step 1). The model never executes anything.'),
  card('2. How do you define a function’s parameters well?', 'With JSON Schema: an object with typed properties, a required list, enums for fixed choices, descriptions with examples and units, and additionalProperties false. Each rule the schema states is a rule you can check. Our validator caught string IDs, missing amounts, an unknown reason, extra fields, broken JSON and a boolean posing as an integer (step 2).'),
  card('3. What is strict mode or structured outputs?', 'Constrained decoding: at each step the provider only allows tokens that keep the output valid for your schema, so the JSON always parses and matches. In our stand-in, free generation was valid 79.2% of the time and strict mode 100%. But only 95.1% were exactly right: a wrong amount is still valid JSON (step 3). Strict mode guarantees shape, not meaning, and supports only part of JSON Schema.'),
  card('4. What do you do when the model returns invalid arguments?', 'Validate before running anything, then send the specific problems back as the tool result and let the model try again, with a cap on rounds. One repair round took valid calls from 79.2% to 96.7% for 1.22 model calls on average; two rounds reached 99.8% (step 4). Never guess a fix silently in code when the value matters, such as an amount.'),
  card('5. Why use enums instead of free text?', 'An enum turns an open question into a choice, so your code can act on the value without guessing. Routing free-text reasons with keywords sent 56.0% of refunds to the right team, because users said “smashed”, “cracked” or “too slow”; with an enum of 5 reasons it was 95.7% (step 5). Keep an “other” value plus an optional free-text note for the rest.'),
  card('6. Should your code coerce bad argument values, like "35 dollars" to 35?', 'Coercion feels helpful but turns some errors into silent wrong values. A lenient parser read “35,50” as 3550 and “3.5e1” as 3.51; a strict one rejected 6 of 8 odd inputs and was never silently wrong (step 6). Reject with a message that says the expected format, and let the model resend. Silent errors are worse than loud ones, above all with money.'),
  card('7. How does streaming work with function calls?', 'The arguments arrive as pieces of a JSON string, so json.loads fails until the last piece. Our call needed all 7 pieces before it parsed (step 7). You can show progress or start work on fields that are already complete, but only run the function on the complete, validated arguments.'),
  card('8. How do you stop a model inventing values during extraction?', 'Make a field nullable (or optional) when the source may not contain it, and say so in its description. With due_date required as a string, the stand-in invented a date for all 198 invoices that had none; with string or null it invented 20 and was right 96.0% of the time (step 8). A required field forces an answer, even a made-up one.'),
  card('9. Are function arguments safe to use directly?', 'No. They come from a model that read user text, so treat them like form input from the internet. String-built SQL returned all 6 rows for “7 OR 1=1”; a parameterised query returned 0, and an integer type in the schema rejected it before it reached the database. Column names cannot be placeholders, so check them against an allowlist (step 9). Never eval arguments, and give the function only the permissions it needs.'),
  card('10. How do you evaluate function calling?', 'Label requests with the right function and arguments, parse the model’s output and compare values, not strings: key order and 35 versus 35.0 do not matter. Raw string match scored 51.5% and parsed (AST-style) match 94.0% on the same 200 calls; per field, amount was the weak one at 96.0% (step 10). This is how the Berkeley Function Calling Leaderboard scores calls.'),
];

const FNC_PRACTICE_CARDS = [
  card('P1. Validate by hand', 'Schema: order_id integer, amount number, reason one of damaged, wrong_item, late, changed_mind, other; note optional; no other fields. The model sends {order_id: 1042, amount: "35", reason: "broken", gift_wrap: true}. List every problem.'),
  card('P2. Repair rounds', '80% of calls are valid first time and each repair round fixes 90% of what is left. Each model call takes 1.5 s. What are the valid rate, average calls and average time after 1 and 2 rounds?'),
  card('P3. What strict mode misses', 'In strict mode 3% of calls have a wrong amount, and 8% pick a free reason of which 30% become a wrong enum value. About how many of 10,000 calls carry a wrong value?'),
  card('P4. Safe SQL', 'Which is safe for a model-chosen value: A f-string WHERE customer = {cid}; B WHERE customer = ? with (cid,); C ORDER BY ? with (col,); D f-string ORDER BY {col} after checking col is in an allowlist?'),
  card('P5. Score five calls', 'Expected {order_id: 7, amount: 35, reason: late}. Predicted: amount 35.0; same keys in another order; amount 53; reason other; order_id "7". Which match after parsing?'),
  card('Say it out loud', 'In one minute: “Our model sometimes sends refunds with the wrong amount or broken JSON. How would you make function calls reliable and safe?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '11-function-calling',
  code,
  factsTitle: 'Function Calling',
  factsFoot: 'The model writes your function’s arguments as JSON that should match a schema. Describe parameters precisely with types, enums and nullable fields, use strict mode where you can, validate everything, send specific errors back for repair, reject rather than coerce, run only complete arguments, treat them as untrusted input, and score calls by parsed values.',
  steps: [
  {
    label: 'Messages and schemas',
    title: 'A function call is a name plus JSON arguments that follow your schema',
    kind: 'Concept',
    body: [
      'You describe a function with a <strong>name</strong>, a <strong>description</strong> and a <strong>JSON Schema</strong> for its parameters. Ours is issue_refund: order_id (integer), amount (number), reason (one of 5 values) and an optional note.',
      'The model replies with a <strong>call</strong>: the function’s name, its arguments and a call ID. Your code runs it and sends the result back with the same ID. The two common formats differ only in shape: OpenAI-style puts calls in tool_calls with arguments as a JSON <em>string</em> and results in a role tool message; Anthropic-style uses tool_use and tool_result blocks with arguments as an <em>object</em>.',
      'After parsing, the arguments are ordinary values: order_id an int, amount an int (JSON has no separate float type for 35), reason a string. Everything else in this lesson is about making those values right.',
    ],
    example: { title: 'One call', steps: [
      'User: “Order 1042 arrived smashed, refund 35 dollars.”',
      'Model: issue_refund with order_id 1042, amount 35, reason damaged.',
      'Code: validate, run, get refund r_77.',
      'Send the result back with call ID call_1.',
    ] },
    note: { title: 'In AI', text: 'Function calling and tool calling mean the same mechanism. This lesson is about the arguments: schemas, validation and safety. 11 Tool Calling is about which tool the model picks.' },
    plain: [
      { term: 'JSON Schema', means: 'A standard way to describe the shape of JSON data.', everyday: 'The fields and rules of a form.', ai: 'Parameter spec.' },
      { term: 'call ID', means: 'An ID linking a call to its result.', everyday: 'A ticket number.', ai: 'tool_call_id / tool_use_id.' },
      { term: 'arguments', means: 'The values the model fills in.', everyday: 'What you write in the form.', ai: 'JSON object.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Function', value: 'issue_refund' },
      { label: 'Parameters', value: '3 required + note' },
      { label: 'Reason values', value: '5 (enum)', hot: true },
      { label: 'Formats shown', value: '2' },
    ],
    view: () => row(
      table({ title: 'where the call and result go', cols: ['call', 'result'],
        rows: [['tool_calls, arguments as string', 'role tool, tool_call_id'], ['tool_use block, input as object', 'tool_result block, tool_use_id']], lead: (i) => ['OpenAI-style', 'Anthropic-style'][i] }),
      col(codeBox(PY_SHAPES, 'python', 'messages.py'), output(OUT_SHAPES, { title: 'Output', tone: (i) => (i === 9 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Validation',
    title: 'Check every call against the schema before running it',
    kind: 'Step',
    body: [
      'A schema is only useful if you check calls against it. Our small validator parses the JSON, then checks <strong>required</strong> fields, <strong>unknown</strong> fields (the schema sets additionalProperties to false), <strong>types</strong> and <strong>enum</strong> values.',
      'Of 7 test calls, only 1 was fine. The others had a string ID “1042”, a missing amount, the reason “smashed” instead of an allowed value, an extra refund_shipping field, a trailing comma (not valid JSON), and true as the order ID.',
      'The last one is a classic trap: in Python, True is an int, so a plain isinstance check would accept it. Real projects use a library such as jsonschema or Pydantic, but the checks are the same, and each problem message says exactly what is wrong.',
    ],
    example: { title: 'Validator checks, in order', steps: [
      'Does it parse as JSON?',
      'Are required fields present, and no others?',
      'Are types right (bool is not an integer)?',
      'Are enum values allowed?',
    ] },
    note: { title: 'Interview tip', text: 'If asked how you would harden a function-calling feature, start here: validate against the schema on every call, and return problems the model can act on. Pydantic models can generate the schema and validate the arguments from one definition.' },
    plain: [
      { term: 'required', means: 'Fields that must be present.', everyday: 'Fields marked with a star.', ai: 'Schema keyword.' },
      { term: 'additionalProperties', means: 'Whether extra fields are allowed.', everyday: 'No notes in the margin.', ai: 'Set to false.' },
      { term: 'enum', means: 'A fixed list of allowed values.', everyday: 'A drop-down menu.', ai: 'Closed choice.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Test calls', value: '7' },
      { label: 'Valid', value: '1', hot: true },
      { label: 'Kinds of problem', value: '6' },
      { label: 'Trap', value: 'True is an int' },
    ],
    view: () => row(
      table({ title: 'what the validator caught', cols: ['problem'],
        rows: [['none'], ['wrong type'], ['missing field'], ['not an allowed value'], ['unknown field'], ['not valid JSON'], ['bool as integer']], lead: (i) => ['good call', 'string id', 'no amount', '“smashed”', 'refund_shipping', 'trailing comma', 'true as id'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_VALID, 'python', 'validate.py'), output(OUT_VALID, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Strict mode',
    title: 'Strict mode guarantees the shape, not the meaning',
    kind: 'Step',
    body: [
      'We made 1,000 refund requests with a known right answer. Our stand-in model writes arguments with set error rates: sometimes a string ID, a missing amount, an extra field, a trailing comma, a free-text reason, or a wrong amount.',
      'With free generation, <strong>79.2%</strong> of calls were valid for the schema and 76.4% exactly right. <strong>Strict mode</strong> (also called structured outputs) uses <strong>constrained decoding</strong>: at each step the provider only allows tokens that keep the output valid, so 100% were valid.',
      'But only <strong>95.1%</strong> were exactly right. A reversed amount (53 instead of 35) or a wrong but allowed reason is perfectly valid JSON. Strict mode removes format errors, not wrong values, so you still check meaning, for example that the amount is at most the order total.',
    ],
    example: { title: 'Turning it on', steps: [
      'OpenAI: strict true on the function.',
      'Anthropic: strict tool use / structured outputs.',
      'Open models: grammar or JSON-schema decoding (vLLM, llama.cpp, Outlines).',
      'Check which schema features are supported.',
    ] },
    note: { title: 'In AI', text: 'Strict modes support only part of JSON Schema: typically every property must be listed as required (use null for optional values) and additionalProperties must be false. Check the provider’s list before relying on it.' },
    plain: [
      { term: 'constrained decoding', means: 'Only allowing tokens that keep the output valid.', everyday: 'A form that will not let you type letters in a date box.', ai: 'Grammar-guided sampling.' },
      { term: 'structured outputs', means: 'Model output guaranteed to match a schema.', everyday: 'A filled-in form, never a letter.', ai: 'Strict mode.' },
      { term: 'semantic error', means: 'Right shape, wrong value.', everyday: 'A neat form with the wrong number.', ai: 'Needs other checks.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Free, valid', value: '79.2%' },
      { label: 'Strict, valid', value: '100%' },
      { label: 'Strict, right', value: '95.1%', hot: true },
      { label: 'Requests', value: '1,000' },
    ],
    view: () => row(
      table({ title: '1,000 refund requests', cols: ['valid', 'exactly right'],
        rows: [['79.2%', '76.4%'], ['100.0%', '95.1%']], lead: (i) => ['free generation', 'strict mode'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_STRICT, 'python', 'strict_mode.py'), output(OUT_STRICT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Repair loop',
    title: 'Send validation errors back and let the model fix them',
    kind: 'Step',
    body: [
      'When strict mode is not available, or a check goes beyond the schema, use a <strong>repair loop</strong>: validate, and if there are problems, send them back to the model as the tool result and ask it to call again.',
      'Our stand-in fixes each flagged problem 90% of the time. With no repair, 79.2% of calls were valid. One repair round raised that to <strong>96.7%</strong> for only <strong>1.22</strong> model calls per request on average, because most calls were fine the first time. Two rounds reached 99.8% valid and 97.6% exactly right.',
      'Cap the rounds (two or three), then fail loudly or hand over to a person. The error text matters: “amount should be number, got str” tells the model what to do; “invalid input” does not.',
    ],
    example: { title: 'A repair round', steps: [
      'Model sends order_id as "1042".',
      'Validator: order_id should be integer, got str.',
      'Send that back as the tool result.',
      'Model resends order_id 1042.',
    ] },
    note: { title: 'In AI', text: 'Libraries such as Instructor wrap this pattern: a Pydantic model defines the schema, validation errors go back to the model, and the call is retried up to a set number of times.' },
    plain: [
      { term: 'repair loop', means: 'Validate, report errors, let the model retry.', everyday: 'A form sent back with the wrong boxes circled.', ai: 'Self-correction.' },
      { term: 'retry cap', means: 'The most rounds you allow.', everyday: 'Three strikes.', ai: 'Avoids endless loops.' },
      { term: 'actionable error', means: 'An error that says how to fix it.', everyday: '“Date must be DD/MM/YYYY.”', ai: 'Better repairs.' },
    ],
    lines: part(4),
    facts: [
      { label: 'No repair', value: '79.2% valid' },
      { label: '1 round', value: '96.7% valid', hot: true },
      { label: 'Calls per request', value: '1.22' },
      { label: '2 rounds', value: '99.8% valid' },
    ],
    view: () => row(
      table({ title: 'free generation + repair', cols: ['valid', 'right', 'calls'],
        rows: [['79.2%', '76.4%', '1.00'], ['96.7%', '94.2%', '1.22'], ['99.8%', '97.6%', '1.24']], lead: (i) => ['0 rounds', '1 round', '2 rounds'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_REPAIR, 'python', 'repair_loop.py'), output(OUT_REPAIR, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Enums',
    title: 'Give the model a closed list when your code must act on the value',
    kind: 'Step',
    body: [
      'Refunds go to different teams by reason. If reason is free text, your code has to guess what “arrived smashed” means. Our keyword router knew words like “broken”, “wrong” and “late”.',
      'With free text, only <strong>56.0%</strong> went to the right team. Users wrote “smashed”, “cracked”, “not what I ordered”, “do not want it” and “too slow”, and the keywords missed them all. With an <strong>enum</strong> of 5 reasons, the model does the mapping and <strong>95.7%</strong> went to the right team.',
      'Use enums for anything your code branches on: status, category, priority, unit. Add an “other” value, and an optional free-text field for details, so the model is never forced to pick a wrong value.',
    ],
    example: { title: 'Good parameter design', steps: [
      'Enum for choices your code acts on.',
      '“other” + an optional note field.',
      'Units in the name or description: amount_dollars.',
      'Examples in descriptions: “like 1042”.',
    ] },
    note: { title: 'Interview tip', text: 'When asked to design a function schema, mention enums, units, examples in descriptions, required versus optional, and keeping parameters few and flat. Deeply nested objects are harder for models to fill in correctly.' },
    plain: [
      { term: 'routing', means: 'Sending a case to the right handler.', everyday: 'Sorting post by address.', ai: 'Branch on a value.' },
      { term: 'closed set', means: 'A fixed list of possible values.', everyday: 'Multiple choice.', ai: 'Enum.' },
      { term: 'free text', means: 'Any words the model likes.', everyday: 'An essay answer.', ai: 'Hard to act on.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Free text', value: '56.0% right team' },
      { label: 'Enum', value: '95.7%', hot: true },
      { label: 'Reasons', value: '5' },
      { label: 'Missed words', value: '5 phrases' },
    ],
    view: () => row(
      table({ title: 'refunds sent to the right team', cols: ['right team'],
        rows: [['56.0%'], ['95.7%']], lead: (i) => ['free text + keywords', 'enum of 5'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_ENUM, 'python', 'enums.py'), output(OUT_ENUM, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 0 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Coercion',
    title: 'Reject bad values loudly instead of fixing them quietly',
    kind: 'Step',
    body: [
      'Sometimes a model sends an amount as text: “35.00”, “35 USD”, “35,50” or “3.5e1”. It is tempting to clean it up in code: keep the digits and the dot, and convert. That is <strong>coercion</strong>.',
      'The lenient parser got 5 of 8 right, but <strong>2 were silently wrong</strong>: “35,50” (35.5 in many countries) became 3550, and “3.5e1” became 3.51. A refund of 3,550 dollars goes out with no error anywhere.',
      'The strict parser accepted only plain numbers: 2 of 8 right and <strong>0 silently wrong</strong>. The other 6 were rejected with a message (“amount must be a number like 35.5”), so the model resends a clean value. A loud failure costs one extra call; a silent one costs money.',
    ],
    example: { title: 'What to do instead', steps: [
      'Type amount as number in the schema.',
      'Reject anything else with a clear message.',
      'Let the model resend.',
      'Coerce only when the meaning is certain.',
    ] },
    note: { title: 'In AI', text: 'Pydantic’s default lax mode coerces “35” to 35; its strict mode does not. Decide per field: an ID typed as a string of digits is safe to convert; an amount with a comma is not.' },
    plain: [
      { term: 'coercion', means: 'Converting a value to the expected type.', everyday: 'Reading a messy handwritten number.', ai: 'Lax parsing.' },
      { term: 'silent error', means: 'A wrong value with no warning.', everyday: 'A typo nobody spots.', ai: 'Worst kind.' },
      { term: 'fail loudly', means: 'Stop with a clear error.', everyday: 'The card machine beeping.', ai: 'Triggers a repair.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Odd inputs', value: '8' },
      { label: 'Lenient, silently wrong', value: '2', hot: true },
      { label: 'Strict, silently wrong', value: '0' },
      { label: 'Worst case', value: '35,50 → 3550' },
    ],
    view: () => row(
      table({ title: '8 odd amount strings', cols: ['right', 'silently wrong'],
        rows: [['5', '2'], ['2', '0']], lead: (i) => ['lenient', 'strict'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_COERCE, 'python', 'coercion.py'), output(OUT_COERCE, { title: 'Output', tone: (i) => (i === 3 || i === 7 ? 'drop' : i === 8 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streamed arguments only parse once the last piece arrives',
    kind: 'Step',
    body: [
      'With streaming on, the model’s call arrives as a series of small pieces of the arguments string. You add each piece to a buffer.',
      'Our call came in <strong>7 pieces</strong>, and json.loads failed on all of them until the last. Fields that are already complete can be read earlier: order_id after piece 1, amount after piece 2 and reason after piece 3, while the long note took four more pieces.',
      'Use the early fields for progress (“Preparing a refund for order 1042…”), but only <strong>run the function on the complete, validated arguments</strong>. A half-received call is not a call.',
    ],
    example: { title: 'Handling a streamed call', steps: [
      'Start a buffer when the call starts.',
      'Append each argument piece, by call index.',
      'On the end event, parse and validate.',
      'Only then run the function.',
    ] },
    note: { title: 'In AI', text: 'OpenAI streams argument pieces in tool_calls deltas keyed by index; Anthropic streams input_json_delta events inside a content block. SDKs offer helpers that assemble them, and some parse partial JSON for live display.' },
    plain: [
      { term: 'stream', means: 'Output sent piece by piece as it is made.', everyday: 'Subtitles appearing word by word.', ai: 'Lower wait.' },
      { term: 'delta', means: 'One small new piece of output.', everyday: 'The next few letters.', ai: 'Stream event.' },
      { term: 'partial JSON', means: 'JSON that is not finished yet.', everyday: 'A sentence cut off mid-word.', ai: 'Does not parse.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Pieces', value: '7' },
      { label: 'Parses after', value: 'piece 7', hot: true },
      { label: 'order_id ready', value: 'piece 1' },
      { label: 'Run function', value: 'only when complete' },
    ],
    view: () => row(
      table({ title: 'a streamed call', cols: ['full JSON', 'fields complete'],
        rows: [['no', '1'], ['no', '2'], ['no', '3'], ['no', '3'], ['yes', '4']], lead: (i) => ['piece 1', 'piece 2', 'piece 3', 'pieces 4 to 6', 'piece 7'][i], rowTone: (i) => (i === 4 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Extraction',
    title: 'A required field forces an answer; a nullable one allows “not there”',
    kind: 'Step',
    body: [
      'Function calling is also used to <strong>extract</strong> data from text into a schema. We pulled due dates from 500 invoices; 198 of them had no due date at all.',
      'With due_date typed as a required string, the stand-in had to put something, so it <strong>invented a date for all 198</strong>. Overall it was right only 60.4% of the time. With the type string <em>or null</em>, it returned null for most of them: 20 invented dates and <strong>96.0%</strong> right.',
      'If the source may not contain a value, make the field nullable (or optional) and say so in the description: “null if the invoice gives no due date”. Under strict mode, where every field must be required, nullable is the way to say “unknown”.',
    ],
    example: { title: 'Extraction schema habits', steps: [
      'Nullable for anything that may be missing.',
      'Description says when to use null.',
      'Validate formats, like dates.',
      'Spot-check against the source.',
    ] },
    note: { title: 'Interview tip', text: 'Hallucinated fields in extraction are a common interview topic. The answer combines schema design (nullable fields), instructions, validation, and checking that extracted values actually appear in the source text.' },
    plain: [
      { term: 'extraction', means: 'Pulling fields out of text.', everyday: 'Copying details from a letter into a form.', ai: 'Structured output.' },
      { term: 'nullable', means: 'A field allowed to be null.', everyday: 'A box you may leave empty.', ai: 'type: [string, null].' },
      { term: 'hallucinated value', means: 'A value the source never gave.', everyday: 'Making up a date to fill a box.', ai: 'Forced by required.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Invoices', value: '500' },
      { label: 'No due date', value: '198' },
      { label: 'Required: invented', value: '198', hot: true },
      { label: 'Nullable: invented', value: '20' },
    ],
    view: () => row(
      table({ title: '500 invoices, 198 without a due date', cols: ['right', 'invented'],
        rows: [['60.4%', '198'], ['96.0%', '20']], lead: (i) => ['string, required', 'string or null'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_EXTRACT, 'python', 'extraction.py'), output(OUT_EXTRACT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : 'drop') })),
    ),
  },
  {
    label: 'Security',
    title: 'Arguments are untrusted input: parameterise, type and allowlist',
    kind: 'Step',
    body: [
      'The model writes arguments after reading user text, so a user can steer them. Treat them like form input from the internet. We ran a real SQLite database with 6 orders and a lookup_orders function.',
      'With <strong>string-built SQL</strong>, customer “7 OR 1=1” returned <strong>all 6 rows</strong>, other customers’ orders included. “7; DROP TABLE orders” only failed because Python’s sqlite3 refuses two statements in one call; other drivers may run it. With a <strong>parameterised query</strong> (the ? placeholder), both returned 0 rows, and an integer type in the schema rejected them before the database.',
      'Placeholders cannot stand in for column names, so a model-chosen sort column must be checked against an <strong>allowlist</strong>. Never pass arguments to eval or a shell, and give each function only the permissions it needs.',
    ],
    example: { title: 'Defences in layers', steps: [
      'Schema types and enums.',
      'Parameterised queries, never string building.',
      'Allowlists for names and paths.',
      'Least privilege and approval for risky actions.',
    ] },
    note: { title: 'In AI', text: 'OWASP’s Top 10 for LLM applications lists improper output handling and excessive agency: model output reaching SQL, shells or browsers unchecked, and tools with more power than the task needs.' },
    plain: [
      { term: 'SQL injection', means: 'Input that changes the meaning of a query.', everyday: 'Writing “and everyone else” on a form.', ai: 'Via arguments.' },
      { term: 'parameterised query', means: 'Values passed separately from the SQL.', everyday: 'Filling boxes, not rewriting the form.', ai: 'The ? placeholder.' },
      { term: 'allowlist', means: 'Only listed values are accepted.', everyday: 'A guest list at the door.', ai: 'For column names.' },
    ],
    lines: part(9),
    facts: [
      { label: 'String-built, 7 OR 1=1', value: '6 rows', hot: true },
      { label: 'Parameterised', value: '0 rows' },
      { label: 'Integer schema', value: 'rejects both' },
      { label: 'Rows left', value: '6' },
    ],
    view: () => row(
      table({ title: 'customer = “7 OR 1=1”', cols: ['rows returned'],
        rows: [['6 (all)'], ['0'], ['rejected']], lead: (i) => ['string-built SQL', 'parameterised', 'integer schema'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_SECURE, 'python', 'secure_arguments.py'), output(OUT_SECURE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 5 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Evaluating calls',
    title: 'Score calls by parsed values, field by field',
    kind: 'Step',
    body: [
      'To measure function calling, label requests with the right function and arguments, then compare. Comparing <strong>raw strings</strong> is a mistake: the same call can list keys in another order or write 35 as 35.0.',
      'On 200 strict-mode calls, raw string match scored only <strong>51.5%</strong>. Parsing the JSON first and comparing values (AST-style match) scored <strong>94.0%</strong>, the true figure. The right function was chosen 99.0% of the time.',
      'Per field, order_id was always right, reason 99.0% and <strong>amount 96.0%</strong>: the weak spot, such as 53 instead of 35. That tells you what to fix: a check that the amount matches the order, or a clearer amount description.',
    ],
    example: { title: 'A function-call test set', steps: [
      'Requests labelled with function + arguments.',
      'Parse, then compare values.',
      'Report full-call and per-field accuracy.',
      'Look at the wrong calls.',
    ] },
    note: { title: 'In AI', text: 'The Berkeley Function Calling Leaderboard scores calls by AST match: parse the call, then check the function name, required parameters and allowed values, ignoring formatting differences.' },
    plain: [
      { term: 'exact match', means: 'The whole call is right.', everyday: 'Every box on the form correct.', ai: 'Full-call accuracy.' },
      { term: 'AST match', means: 'Comparing parsed structure, not text.', everyday: 'Same meaning, any handwriting.', ai: 'BFCL style.' },
      { term: 'per-field accuracy', means: 'How often each argument is right.', everyday: 'Which box people get wrong.', ai: 'Finds weak fields.' },
    ],
    lines: part(10),
    facts: [
      { label: 'String match', value: '51.5%' },
      { label: 'Parsed match', value: '94.0%', hot: true },
      { label: 'Right function', value: '99.0%' },
      { label: 'Weakest field', value: 'amount 96.0%' },
    ],
    view: () => row(
      col(
        table({ title: '200 labelled calls', cols: ['score'],
          rows: [['51.5%'], ['94.0%'], ['96.0%']], lead: (i) => ['raw string match', 'parsed match', 'amount field'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') }),
        callout('Describe parameters with types, enums and nullable fields, prefer strict mode, validate every call, send specific errors back, reject instead of coercing, run only complete arguments, treat them as untrusted, and score by parsed values.', 'hot'),
      ),
      col(codeBox(PY_EVAL, 'python', 'evaluate_calls.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 || i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about function calling',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 4 and 9 come up most: what function calling is, strict mode, handling invalid arguments, and argument safety. Be ready to write a JSON schema for a function and say how you would validate it.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe one function your product would expose: its schema with types, enums and nullable fields, how you validate and repair calls, what you check beyond the schema, how you keep it safe, and how you score it.' },
    view: () => row(col(...FNC_QA.slice(0, 5)), col(...FNC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is validating by hand; 2 is repair rounds; 3 is what strict mode misses; 4 is safe SQL; 5 is scoring calls.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Pick one function from your MERN app’s API, write its JSON schema, and call it from a model with plain API calls. Write 50 labelled requests, validate every call, add a repair loop, try strict mode, measure full-call and per-field accuracy, and test it with an injection attempt in the user text.' },
    lines: part(11),
    view: () => row(
      col(...FNC_PRACTICE_CARDS),
      col(
        codeBox(FNC_PY_PRACTICE, 'python', 'practice.py'),
        output(FNC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
