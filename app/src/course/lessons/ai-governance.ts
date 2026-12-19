// 17 · AI Governance: frameworks (EU AI Act, NIST AI RMF, ISO/IEC 42001), an AI
// inventory with shadow-AI discovery, EU AI Act risk tiers with a simplified rule
// set, duties and deadlines as amended by the 2026 AI Omnibus, an acceptable-use
// policy as code, proportionate impact reviews, vendor due diligence, a
// hash-chained audit log, governance metrics and incidents, and the operating
// model. The company, systems, vendors and scores are made-up examples, and the
// rule set is a teaching simplification, not legal advice. Dates were checked
// against published summaries of the AI Act and the AI Omnibus.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_FRAME = String.raw`# 1. AI governance: who decides, by which rules, with what evidence
FRAMEWORKS = {
    'EU AI Act':        ('law', 'risk tiers with duties for providers and deployers; in force since 1 Aug 2024, phased in'),
    'NIST AI RMF 1.0':  ('voluntary framework', 'four functions: Govern, Map, Measure, Manage; plus a generative AI profile (2024)'),
    'ISO/IEC 42001':    ('certifiable standard', 'an AI management system, audited like ISO 27001 for security'),
    'GDPR':             ('law', 'personal data, automated decisions, DPIAs (17 Data Privacy)'),
    'sector rules':     ('law / regulator', 'credit, hiring, health and insurance rules still apply when AI is used'),
}
for name, (kind, what) in FRAMEWORKS.items():
    print('%-16s %-22s %s' % (name, kind, what))
NIST = {'Govern': 'policies, roles, culture, accountability', 'Map': 'context, intended use, who is affected',
        'Measure': 'test and track risks with metrics', 'Manage': 'prioritise, treat, monitor, respond'}
print('NIST AI RMF:', '; '.join('%s = %s' % kv for kv in NIST.items()))
print('governance answers three questions for every AI system: who owns it, what rules apply, and where is the evidence')`;
const OUT_FRAME = String.raw`EU AI Act        law                    risk tiers with duties for providers and deployers; in force since 1 Aug 2024, phased in
NIST AI RMF 1.0  voluntary framework    four functions: Govern, Map, Measure, Manage; plus a generative AI profile (2024)
ISO/IEC 42001    certifiable standard   an AI management system, audited like ISO 27001 for security
GDPR             law                    personal data, automated decisions, DPIAs (17 Data Privacy)
sector rules     law / regulator        credit, hiring, health and insurance rules still apply when AI is used
NIST AI RMF: Govern = policies, roles, culture, accountability; Map = context, intended use, who is affected; Measure = test and track risks with metrics; Manage = prioritise, treat, monitor, respond
governance answers three questions for every AI system: who owns it, what rules apply, and where is the evidence`;
const PY_INV = String.raw`# 2. An AI inventory: you cannot govern what you do not know about (including "shadow AI")
import pandas as pd
inventory = pd.DataFrame([
    {'system': 'support chatbot',      'owner': 'Customer Care', 'vendor': 'LLM API',   'data': 'personal',  'decides_about_people': False, 'users': 'customers'},
    {'system': 'loan pre-screen',      'owner': 'Credit Risk',   'vendor': 'in-house',  'data': 'financial', 'decides_about_people': True,  'users': 'staff'},
    {'system': 'CV ranking',           'owner': None,            'vendor': 'HR SaaS',   'data': 'personal',  'decides_about_people': True,  'users': 'HR'},
    {'system': 'code assistant',       'owner': 'Engineering',   'vendor': 'IDE plugin', 'data': 'source code', 'decides_about_people': False, 'users': 'developers'},
    {'system': 'marketing image gen',  'owner': 'Marketing',     'vendor': 'image API', 'data': 'none',      'decides_about_people': False, 'users': 'public'},
])
proxy_log = ['chat.example-llm.com', 'chat.example-llm.com', 'api.example-llm.com', 'notes-ai.example.app', 'translate-ai.example.io', 'notes-ai.example.app']
known_domains = {'api.example-llm.com'}
shadow = sorted(set(proxy_log) - known_domains)
print(inventory.fillna({'owner': '(none)'}).to_string(index=False))
print('no owner:', list(inventory[inventory.owner.isna()].system))
print('shadow AI seen in web proxy logs, not in the inventory: %s (%d visits)' % (shadow, sum(d in shadow for d in proxy_log)))`;
const OUT_INV = String.raw`             system         owner     vendor        data  decides_about_people      users
    support chatbot Customer Care    LLM API    personal                 False  customers
    loan pre-screen   Credit Risk   in-house   financial                  True      staff
         CV ranking        (none)    HR SaaS    personal                  True         HR
     code assistant   Engineering IDE plugin source code                 False developers
marketing image gen     Marketing  image API        none                 False     public
no owner: ['CV ranking']
shadow AI seen in web proxy logs, not in the inventory: ['chat.example-llm.com', 'notes-ai.example.app', 'translate-ai.example.io'] (5 visits)`;
const PY_TIER = String.raw`# 3. Classify each system by EU AI Act risk tier (a simplified rule set, not legal advice)
PROHIBITED = ['social scoring', 'emotion recognition at work', 'untargeted face scraping', 'manipulates vulnerable people']
HIGH_RISK_AREAS = {'employment': ['cv', 'hiring', 'recruit', 'promotion'], 'essential services': ['loan', 'credit', 'life insurance'],
                   'education': ['exam', 'admission'], 'biometrics': ['face id', 'biometric']}
TRANSPARENCY = ['chatbot', 'image gen', 'deepfake', 'voice clone']
def ai_act_tier(system, purpose):
    text = (system + ' ' + purpose).lower()
    if any(p in text for p in PROHIBITED): return 'prohibited', 'banned since 2 Feb 2025'
    for area, words in HIGH_RISK_AREAS.items():
        if any(w in text for w in words): return 'high-risk', 'Annex III: %s' % area
    if any(w in text for w in TRANSPARENCY): return 'limited (transparency)', 'tell people it is AI; label generated content'
    return 'minimal', 'no specific duties; voluntary codes'
cases = [('support chatbot', 'answers customer questions'), ('loan pre-screen', 'credit decision support'), ('CV ranking', 'ranks applicants for hiring'),
         ('code assistant', 'suggests code to developers'), ('marketing image gen', 'creates ad images'),
         ('staff mood monitor', 'emotion recognition at work from webcams'), ('warehouse forecast', 'predicts stock levels')]
tiers = {}
for system, purpose in cases:
    tier, why = ai_act_tier(system, purpose); tiers[system] = tier
    print('%-20s %-24s %s' % (system, tier, why))
print('counts:', pd.Series(tiers).value_counts().to_dict())
print('your role matters too: a provider builds or sells the system; a deployer uses it, with lighter but real duties')`;
const OUT_TIER = String.raw`support chatbot      limited (transparency)   tell people it is AI; label generated content
loan pre-screen      high-risk                Annex III: essential services
CV ranking           high-risk                Annex III: employment
code assistant       minimal                  no specific duties; voluntary codes
marketing image gen  limited (transparency)   tell people it is AI; label generated content
staff mood monitor   prohibited               banned since 2 Feb 2025
warehouse forecast   minimal                  no specific duties; voluntary codes
counts: {'limited (transparency)': 2, 'high-risk': 2, 'minimal': 2, 'prohibited': 1}
your role matters too: a provider builds or sells the system; a deployer uses it, with lighter but real duties`;
const PY_DATES = String.raw`# 4. Duties and deadlines: what each tier needs, and how many days are left (from 19 Dec 2026)
import datetime as dt
TODAY = dt.date(2026, 12, 19)
DEADLINES = {  # EU AI Act dates as amended by the 2026 AI Omnibus (published in the Official Journal on 24 July 2026)
    'prohibited practices':                 dt.date(2025, 2, 2),
    'general-purpose AI model duties':      dt.date(2025, 8, 2),
    'transparency duties (Article 50)':     dt.date(2026, 8, 2),
    'labelling generated content (50(2))':  dt.date(2026, 12, 2),
    'high-risk, Annex III areas':           dt.date(2027, 12, 2),
    'high-risk, products under Annex I':    dt.date(2028, 8, 2),
}
for what, day in DEADLINES.items():
    left = (day - TODAY).days
    print('%-38s %s  %s' % (what, day.strftime('%d %b %Y'), 'in force' if left <= 0 else '%d days left' % left))
HIGH_RISK_DUTIES = ['risk management system', 'data governance', 'technical documentation', 'logging', 'transparency to deployers',
                    'human oversight', 'accuracy, robustness, cybersecurity', 'quality management', 'conformity assessment, CE mark, EU database']
DEPLOYER_DUTIES = ['use as instructed', 'human oversight by trained staff', 'keep logs', 'inform affected people', 'fundamental-rights impact assessment (some deployers)']
print('high-risk provider duties (%d): %s' % (len(HIGH_RISK_DUTIES), '; '.join(HIGH_RISK_DUTIES)))
print('deployer duties: %s' % '; '.join(DEPLOYER_DUTIES))
print('maximum fines: 35M EUR or 7 percent of worldwide turnover for prohibited practices; 15M EUR or 3 percent for most other breaches')`;
const OUT_DATES = String.raw`prohibited practices                   02 Feb 2025  in force
general-purpose AI model duties        02 Aug 2025  in force
transparency duties (Article 50)       02 Aug 2026  in force
labelling generated content (50(2))    02 Dec 2026  in force
high-risk, Annex III areas             02 Dec 2027  348 days left
high-risk, products under Annex I      02 Aug 2028  592 days left
high-risk provider duties (9): risk management system; data governance; technical documentation; logging; transparency to deployers; human oversight; accuracy, robustness, cybersecurity; quality management; conformity assessment, CE mark, EU database
deployer duties: use as instructed; human oversight by trained staff; keep logs; inform affected people; fundamental-rights impact assessment (some deployers)
maximum fines: 35M EUR or 7 percent of worldwide turnover for prohibited practices; 15M EUR or 3 percent for most other breaches`;
const PY_POLICY = String.raw`# 5. An acceptable-use policy as code: which AI tools may see which data
DATA_CLASSES = ['public', 'internal', 'confidential', 'personal', 'secret']          # least to most sensitive
TOOLS = {'company LLM (enterprise)': 'personal',         # contract: no training on our data, EU region
         'approved code assistant': 'confidential',
         'free public chatbot': 'public',
         'unknown extension': None}
def allowed(tool, data_class):
    limit = TOOLS.get(tool)
    if limit is None: return False, 'tool not approved: request a review'
    ok = DATA_CLASSES.index(data_class) <= DATA_CLASSES.index(limit)
    return ok, 'ok' if ok else 'data too sensitive for this tool (allowed up to %s)' % limit
requests = [('free public chatbot', 'public', 'rewrite a blog intro'), ('free public chatbot', 'personal', 'summarise customer complaints'),
            ('company LLM (enterprise)', 'personal', 'summarise customer complaints'),
            ('approved code assistant', 'secret', 'debug code with API keys in it'), ('unknown extension', 'internal', 'summarise a meeting')]
for tool, dc, task in requests:
    ok, why = allowed(tool, dc)
    print('%-5s %-24s %-12s %s' % ('ALLOW' if ok else 'BLOCK', tool, dc, why))
print('a policy people can follow has an approved option for each common task; otherwise they use shadow tools')`;
const OUT_POLICY = String.raw`ALLOW free public chatbot      public       ok
BLOCK free public chatbot      personal     data too sensitive for this tool (allowed up to public)
ALLOW company LLM (enterprise) personal     ok
BLOCK approved code assistant  secret       data too sensitive for this tool (allowed up to confidential)
BLOCK unknown extension        internal     tool not approved: request a review
a policy people can follow has an approved option for each common task; otherwise they use shadow tools`;
const PY_REVIEW = String.raw`# 6. An impact assessment that routes each new AI use case to the right level of review
QUESTIONS = {'decides about people (hiring, credit, health)': 3, 'uses personal or special-category data': 2, 'fully automated, no human check': 3,
             'public-facing or generates content': 1, 'vendor model we cannot inspect': 1, 'children or vulnerable users': 3}
def assess(answers):
    score = sum(w for q, w in QUESTIONS.items() if answers.get(q))
    tier = tiers.get(answers['system'], 'minimal')
    if tier == 'prohibited': return score, 'STOP: prohibited use', 0
    if tier == 'high-risk' or score >= 6: return score, 'full review board (legal, risk, security, data, business)', 20
    if score >= 3: return score, 'standard review (risk + security)', 10
    return score, 'light review (owner self-assessment, logged)', 2
for a in [{'system': 'CV ranking', 'decides about people (hiring, credit, health)': True, 'uses personal or special-category data': True, 'vendor model we cannot inspect': True},
          {'system': 'support chatbot', 'uses personal or special-category data': True, 'public-facing or generates content': True},
          {'system': 'warehouse forecast'},
          {'system': 'staff mood monitor', 'uses personal or special-category data': True}]:
    score, path, days = assess(a)
    print(('%-20s score %2d -> %-58s %s' % (a['system'], score, path, ('target %d working days' % days) if days else '')).rstrip())
print('proportionate review: most use cases are low risk and should move fast; the board’s time goes to the few that are not')`;
const OUT_REVIEW = String.raw`CV ranking           score  6 -> full review board (legal, risk, security, data, business)  target 20 working days
support chatbot      score  3 -> standard review (risk + security)                          target 10 working days
warehouse forecast   score  0 -> light review (owner self-assessment, logged)               target 2 working days
staff mood monitor   score  2 -> STOP: prohibited use
proportionate review: most use cases are low risk and should move fast; the board’s time goes to the few that are not`;
const PY_VENDOR = String.raw`# 7. Third-party AI: due diligence on vendors before their AI touches your data or customers
VENDOR_QS = {'trains on customer data by default': -3, 'zero or short data retention option': 2, 'data processing agreement offered': 2,
             'region choice (EU/US)': 1, 'model card or system card published': 1, 'independent audit (ISO 42001 or SOC 2)': 2,
             'incident notification within 72 hours in contract': 1, 'can export or delete our data on exit': 1}
vendors = {'HR SaaS (CV ranking)': {'trains on customer data by default': True, 'data processing agreement offered': True, 'region choice (EU/US)': True},
           'LLM API': {'zero or short data retention option': True, 'data processing agreement offered': True, 'region choice (EU/US)': True,
                       'model card or system card published': True, 'independent audit (ISO 42001 or SOC 2)': True, 'can export or delete our data on exit': True}}
for v, ans in vendors.items():
    score = sum(w for q, w in VENDOR_QS.items() if ans.get(q))
    gaps = [q for q, w in VENDOR_QS.items() if w > 0 and not ans.get(q)]
    flags = [q for q, w in VENDOR_QS.items() if w < 0 and ans.get(q)]
    print('%-22s score %2d of %d | red flags %s | missing %s' % (v, score, sum(w for w in VENDOR_QS.values() if w > 0), flags, gaps[:3]))
print('for the high-risk CV tool, the deployer still has duties: human oversight, logs, telling candidates, and checking the vendor’s conformity')`;
const OUT_VENDOR = String.raw`HR SaaS (CV ranking)   score  0 of 10 | red flags ['trains on customer data by default'] | missing ['zero or short data retention option', 'model card or system card published', 'independent audit (ISO 42001 or SOC 2)']
LLM API                score  9 of 10 | red flags [] | missing ['incident notification within 72 hours in contract']
for the high-risk CV tool, the deployer still has duties: human oversight, logs, telling candidates, and checking the vendor’s conformity`;
const PY_AUDIT = String.raw`# 8. Evidence: a tamper-evident audit log of approvals and decisions (hash chain)
import hashlib, json
def add(log, event):
    prev = log[-1]['hash'] if log else '0' * 64
    body = json.dumps(event, sort_keys=True)
    log.append({'event': event, 'prev': prev, 'hash': hashlib.sha256((prev + body).encode()).hexdigest()})
def verify(log):
    prev = '0' * 64
    for i, e in enumerate(log):
        if e['prev'] != prev or hashlib.sha256((prev + json.dumps(e['event'], sort_keys=True)).encode()).hexdigest() != e['hash']: return 'broken at entry %d' % i
        prev = e['hash']
    return 'intact (%d entries)' % len(log)
audit = []
add(audit, {'ts': '2026-11-02', 'system': 'loan pre-screen', 'action': 'impact assessment approved', 'by': 'risk board'})
add(audit, {'ts': '2026-11-20', 'system': 'loan pre-screen', 'action': 'model v1.3 released', 'by': 'ci', 'model_sha256': 'b7e1c0'})
add(audit, {'ts': '2026-12-05', 'system': 'loan pre-screen', 'action': 'fairness alert: parity ratio 0.599', 'by': 'monitor'})
add(audit, {'ts': '2026-12-06', 'system': 'loan pre-screen', 'action': 'alert acknowledged, fix planned for v1.4', 'by': 'Credit Risk owner'})
print('chain:', verify(audit), '| last hash', audit[-1]['hash'][:16])
audit[2]['event']['action'] = 'fairness check passed'                 # someone edits history to hide the alert
print('after editing entry 2:', verify(audit))
print('store the latest hash somewhere separate (or use a write-once store); then any edit to history shows')`;
const OUT_AUDIT = String.raw`chain: intact (4 entries) | last hash 133ab229a6fc6dcf
after editing entry 2: broken at entry 2
store the latest hash somewhere separate (or use a write-once store); then any edit to history shows`;
const PY_METRIC = String.raw`# 9. Governance metrics and AI incidents: what the board sees each month
inv = inventory.assign(tier=inventory.system.map(tiers), assessed=[True, True, False, True, True],
                       last_review=pd.to_datetime(['2026-11-02', '2026-11-02', '2025-09-10', '2026-06-01', '2026-01-15']))
kpis = {'AI systems known': len(inv) + len(shadow), 'in the inventory': len(inv), 'with an owner': int(inv.owner.notna().sum()),
        'high-risk with an assessment': '%d of %d' % (int(inv[(inv.tier == 'high-risk') & inv.assessed].shape[0]), int((inv.tier == 'high-risk').sum())),
        'reviews overdue (over 12 months)': int(((pd.Timestamp(TODAY) - inv.last_review).dt.days > 365).sum())}
for k, v in kpis.items(): print('%-34s %s' % (k, v))
incidents = [('2026-12-05', 'loan pre-screen', 'fairness floor breached', 'medium', False),
             ('2026-12-11', 'support chatbot', 'gave another customer’s order status', 'high', True),
             ('2026-12-14', 'marketing image gen', 'image too similar to a competitor logo', 'low', False)]
for day, sysname, what, sev, personal in incidents:
    notes = []
    if personal: notes.append('personal data breach: GDPR notice to the regulator within 72 hours if it is a risk to people')
    if tiers.get(sysname) == 'high-risk' and sev == 'high': notes.append('serious incident: report to the market authority (AI Act, within 15 days)')
    print('%s %-20s %-40s %-6s %s' % (day, sysname, what, sev, '; '.join(notes) or 'internal fix and review'))`;
const OUT_METRIC = String.raw`AI systems known                   8
in the inventory                   5
with an owner                      4
high-risk with an assessment       1 of 2
reviews overdue (over 12 months)   1
2026-12-05 loan pre-screen      fairness floor breached                  medium internal fix and review
2026-12-11 support chatbot      gave another customer’s order status     high   personal data breach: GDPR notice to the regulator within 72 hours if it is a risk to people
2026-12-14 marketing image gen  image too similar to a competitor logo   low    internal fix and review`;
const PY_OPS = String.raw`# 10. The operating model: roles, the ISO/IEC 42001 structure, and a maturity check
RACI = {  # activity: (Responsible, Accountable, Consulted, Informed)
    'register a new AI system':   ('product team', 'system owner', 'AI governance office', 'risk board'),
    'impact assessment':          ('system owner', 'risk board', 'legal, security, privacy', 'leadership'),
    'release a model':            ('ML engineers', 'system owner', 'governance office', 'support'),
    'respond to an incident':     ('on-call engineer', 'system owner', 'legal, privacy', 'leadership, regulator if required'),
}
for act, (r, a, c, i) in RACI.items():
    print('%-26s R: %-16s A: %-14s C: %-24s I: %s' % (act, r, a, c, i))
ISO42001 = ['4 context of the organisation', '5 leadership and AI policy', '6 planning: risks, impact assessments, objectives', '7 support: skills, documents',
            '8 operation: lifecycle controls', '9 performance evaluation: monitoring, internal audit', '10 improvement: corrective action']
print('ISO/IEC 42001 clauses:', ' | '.join(ISO42001))
maturity = {'inventory': 2, 'risk classification': 3, 'policies': 2, 'review process': 3, 'vendor checks': 1, 'monitoring and incidents': 2, 'audit evidence': 2}
print('maturity (1 ad hoc .. 5 optimised): average %.1f; weakest: %s' % (sum(maturity.values()) / len(maturity), min(maturity, key=maturity.get)))
print('start small: inventory, owners, risk tiers and a light review path; then add evidence, vendor checks and audits')`;
const OUT_OPS = String.raw`register a new AI system   R: product team     A: system owner   C: AI governance office     I: risk board
impact assessment          R: system owner     A: risk board     C: legal, security, privacy I: leadership
release a model            R: ML engineers     A: system owner   C: governance office        I: support
respond to an incident     R: on-call engineer A: system owner   C: legal, privacy           I: leadership, regulator if required
ISO/IEC 42001 clauses: 4 context of the organisation | 5 leadership and AI policy | 6 planning: risks, impact assessments, objectives | 7 support: skills, documents | 8 operation: lifecycle controls | 9 performance evaluation: monitoring, internal audit | 10 improvement: corrective action
maturity (1 ad hoc .. 5 optimised): average 2.1; weakest: vendor checks
start small: inventory, owners, risk tiers and a light review path; then add evidence, vendor checks and audits`;
const GOV_PY_PRACTICE = String.raw`import math, datetime as dt
# P1 days from 19 Dec 2026 to the Annex III high-risk deadline of 2 Dec 2027, and in weeks
d = (dt.date(2027, 12, 2) - dt.date(2026, 12, 19)).days
print('P1 %d days, about %.0f weeks' % (d, d / 7))
# P2 a company with 2 billion EUR worldwide turnover: maximum fine for a prohibited practice (35M or 7%, whichever is higher) and for other breaches (15M or 3%)
print('P2 prohibited: %.0fM EUR; other breaches: %.0fM EUR' % (max(35, 2000 * 0.07), max(15, 2000 * 0.03)))
# P3 40 new use cases a quarter: 10% full review (6 board hours), 30% standard (2 hours), 60% light (0.5 hours)
print('P3 %.0f review hours a quarter' % (40 * (0.1 * 6 + 0.3 * 2 + 0.6 * 0.5)))
# P4 12,000 visits a month to AI tools, 70% to approved tools
print('P4 %d visits to unapproved tools a month' % (12_000 * 0.3))
# P5 a hash-chained log of 1,000 entries; someone edits entry 400
print('P5 verification breaks at entry 400; a forger must recompute %d hashes from entry 400 on, and still cannot match a latest hash stored elsewhere' % (1000 - 400))`;
const GOV_OUT_PRACTICE = String.raw`P1 348 days, about 50 weeks
P2 prohibited: 140M EUR; other breaches: 60M EUR
P3 60 review hours a quarter
P4 3600 visits to unapproved tools a month
P5 verification breaks at entry 400; a forger must recompute 600 hashes from entry 400 on, and still cannot match a latest hash stored elsewhere`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['frameworks', PY_FRAME],
  ['AI inventory', PY_INV],
  ['EU AI Act risk tiers', PY_TIER],
  ['duties and deadlines', PY_DATES],
  ['acceptable-use policy', PY_POLICY],
  ['impact reviews', PY_REVIEW],
  ['vendor due diligence', PY_VENDOR],
  ['tamper-evident evidence', PY_AUDIT],
  ['metrics and incidents', PY_METRIC],
  ['operating model', PY_OPS],
  ['practice: solutions', GOV_PY_PRACTICE],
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

const GOV_QA = [
  card('1. What is AI governance?', 'The rules, roles and evidence that decide how an organisation builds, buys and uses AI (step 1). It answers three questions for every system: who owns it, what rules apply, and where the evidence is. Common anchors are the EU AI Act (law), NIST’s AI Risk Management Framework with Govern, Map, Measure and Manage (voluntary) and ISO/IEC 42001 (a certifiable management system).'),
  card('2. Why start with an AI inventory?', 'You cannot govern what you do not know about (step 2). The example inventory had 5 systems, one with no owner (CV ranking), and web proxy logs showed 3 AI tools staff used that were not in it: “shadow AI”. Each entry needs an owner, purpose, vendor, data and whether it decides about people.'),
  card('3. How does the EU AI Act classify AI systems?', 'By risk (step 3). Prohibited practices (for example social scoring or emotion recognition at work) are banned; high-risk uses in Annex III areas such as employment, credit and education carry heavy duties; limited-risk systems such as chatbots and generated content have transparency duties; the rest is minimal. In the example, CV ranking and loan pre-screening were high-risk and a staff mood monitor was prohibited.'),
  card('4. When do the EU AI Act duties apply?', 'In phases (step 4). Prohibitions since 2 Feb 2025, general-purpose AI model duties since 2 Aug 2025, transparency duties since 2 Aug 2026, and, after the 2026 AI Omnibus, high-risk duties for Annex III areas from 2 Dec 2027 and for Annex I products from 2 Aug 2028. Fines reach 35M EUR or 7% of worldwide turnover for prohibited practices.'),
  card('5. What duties do high-risk providers and deployers have?', 'Providers need a risk management system, data governance, technical documentation, logging, transparency to deployers, human oversight, accuracy and robustness, a quality management system and a conformity assessment with CE marking (step 4). Deployers use it as instructed, assign trained human oversight, keep logs, inform affected people and, in some cases, assess fundamental-rights impact.'),
  card('6. How do you govern employees’ use of generative AI?', 'An acceptable-use policy as code: approved tools and the most sensitive data class each may see (step 5). Personal data was allowed in the enterprise LLM under contract, but blocked in a free public chatbot; secrets were blocked even in the approved code assistant; an unknown extension needed review. Give an approved option for each common task, or people use shadow tools.'),
  card('7. How do you review new AI use cases without slowing everything?', 'Proportionate review: an impact questionnaire scores each use case and routes it (step 6). CV ranking went to the full board (20 working days), the chatbot to a standard review (10), a stock forecast to a logged self-assessment (2), and the mood monitor was stopped as prohibited. Most use cases are low risk and should move fast.'),
  card('8. How do you govern third-party AI?', 'Due diligence before their AI touches your data: training on customer data, retention, a data processing agreement, region, model documentation, independent audits, incident notice and exit terms (step 7). The HR vendor scored 0 of 10 with a red flag for training on customer data; the LLM API scored 9. As a deployer of high-risk AI, you keep your own duties.'),
  card('9. What evidence do auditors expect, and how do you make it trustworthy?', 'Records of assessments, approvals, releases, monitoring alerts and responses (step 8). A hash-chained log links each entry to the previous one, so editing the fairness alert broke verification at entry 2. Store the latest hash separately or use write-once storage.'),
  card('10. How is governance run day to day?', 'With metrics, incident handling and clear roles (steps 9 and 10): systems known versus inventoried (8 vs 5), owners, high-risk systems assessed (1 of 2), overdue reviews; incident rules such as GDPR’s 72-hour breach notice and AI Act serious-incident reports within 15 days; a RACI per activity; ISO/IEC 42001’s clauses 4 to 10; and a maturity check to choose what to improve next.'),
];

const GOV_PRACTICE_CARDS = [
  card('P1. Deadline', 'How many days and weeks are there from 19 Dec 2026 to the Annex III high-risk deadline of 2 Dec 2027?'),
  card('P2. Fines', 'A company has 2 billion EUR worldwide turnover. What is the maximum fine for a prohibited practice (35M or 7%, whichever is higher) and for other breaches (15M or 3%)?'),
  card('P3. Review capacity', '40 new use cases a quarter: 10% full review at 6 board hours, 30% standard at 2 hours, 60% light at 0.5 hours. Total hours?'),
  card('P4. Shadow AI', '12,000 visits a month to AI tools, 70% to approved ones. How many visits to unapproved tools?'),
  card('P5. Hash chain', 'A hash-chained log has 1,000 entries and someone edits entry 400. Where does verification fail, and what must a forger do?'),
  card('Say it out loud', 'In one minute: “Our company uses five AI tools and wants to sell in the EU. Where would you start with AI governance?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '17-ai-governance',
  code,
  factsTitle: 'AI Governance',
  factsFoot: 'AI governance decides who owns each AI system, which rules apply and where the evidence is. Keep an inventory that includes shadow AI, classify systems by risk (the EU AI Act’s tiers), track duties and deadlines, turn policies into checks, route new use cases to proportionate reviews, vet vendors, keep tamper-evident evidence, report metrics and incidents, and run it with clear roles, a management system and steady improvement.',
  steps: [
  {
    label: 'Frameworks',
    title: 'AI governance: who decides, by which rules, with what evidence',
    kind: 'Concept',
    body: [
      '<strong>AI governance</strong> is how an organisation decides what AI it builds, buys and uses, under which rules, and how it proves it followed them. For every system it answers: <strong>who owns it</strong>, <strong>what rules apply</strong>, and <strong>where the evidence is</strong>.',
      'The main anchors: the <strong>EU AI Act</strong>, a law in force since 1 Aug 2024 and phased in; the <strong>NIST AI Risk Management Framework</strong>, a voluntary framework with four functions, Govern, Map, Measure and Manage; and <strong>ISO/IEC 42001</strong>, a certifiable AI management system, audited like ISO 27001.',
      'Existing laws still apply when AI is used: GDPR for personal data (17 Data Privacy), and sector rules for credit, hiring, health and insurance. Governance connects the work of the previous lessons into one process.',
    ],
    example: { title: 'Three questions per system', steps: [
      'Who owns it?',
      'Which rules apply?',
      'Where is the evidence?',
      'Who reviews it, and when?',
    ] },
    note: { title: 'In practice', text: 'Many companies sell into the EU, so the AI Act often sets the bar even outside Europe, much as GDPR did for privacy.' },
    plain: [
      { term: 'AI governance', means: 'Rules, roles and evidence for AI.', everyday: 'A company’s rulebook and referees.', ai: 'Owner, rules, evidence.' },
      { term: 'NIST AI RMF', means: 'Voluntary US risk framework.', everyday: 'A safety handbook.', ai: 'Govern, Map, Measure, Manage.' },
      { term: 'ISO/IEC 42001', means: 'Certifiable AI management standard.', everyday: 'A certificate on the wall.', ai: 'Audited.' },
    ],
    lines: part(1),
    facts: [
      { label: 'EU AI Act in force', value: '1 Aug 2024', hot: true },
      { label: 'NIST functions', value: 'Govern, Map, Measure, Manage' },
      { label: 'Certifiable', value: 'ISO/IEC 42001' },
      { label: 'Still applies', value: 'GDPR, sector rules' },
    ],
    view: () => row(
      table({ title: 'governance anchors', cols: ['type'],
        rows: [['law'], ['voluntary framework'], ['certifiable standard'], ['law']],
        lead: (i) => ['EU AI Act', 'NIST AI RMF', 'ISO/IEC 42001', 'GDPR'][i], rowTone: (i) => (i === 0 ? 'hot' : '') }),
      col(codeBox(PY_FRAME, 'python', 'frameworks.py'), output(OUT_FRAME, { title: 'Output', tone: (i) => (i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Inventory',
    title: 'An AI inventory: you cannot govern what you do not know about',
    kind: 'Step',
    body: [
      'Governance starts with an <strong>AI inventory</strong> (or register): every AI system, its <strong>owner</strong>, purpose, vendor, data and whether it makes or supports decisions about people.',
      'The example company listed 5 systems. One, <strong>CV ranking</strong> bought inside an HR SaaS product, had <strong>no owner</strong>. Web proxy logs showed <strong>3 more AI tools</strong> staff were using that nobody had registered: <strong>shadow AI</strong>.',
      'Find systems from several sources: procurement and expense records, cloud bills, proxy and SSO logs, code repositories (API keys for model providers) and simply asking teams. AI features added to existing SaaS tools are easy to miss.',
    ],
    example: { title: 'Inventory fields', steps: [
      'System, purpose, owner',
      'Vendor or in-house, model used',
      'Data used, people affected',
      'Risk tier, last review date',
    ] },
    note: { title: 'In practice', text: 'Make registering easy, a short form linked from procurement and deployment pipelines, or the inventory will always lag behind reality.' },
    plain: [
      { term: 'AI inventory', means: 'List of all AI systems in use.', everyday: 'A list of every machine in a factory.', ai: '5 systems.' },
      { term: 'shadow AI', means: 'AI tools used without approval.', everyday: 'Personal gadgets on the office network.', ai: '3 found.' },
      { term: 'system owner', means: 'The person accountable for a system.', everyday: 'The named driver on the insurance.', ai: 'CV ranking had none.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Registered systems', value: '5' },
      { label: 'Without an owner', value: '1 (CV ranking)', hot: true },
      { label: 'Shadow AI tools', value: '3' },
      { label: 'Visits to them', value: '5' },
    ],
    view: () => row(
      table({ title: 'inventory', cols: ['owner', 'decides about people'],
        rows: [['Customer Care', 'no'], ['Credit Risk', 'yes'], ['none', 'yes'], ['Engineering', 'no'], ['Marketing', 'no']],
        lead: (i) => ['support chatbot', 'loan pre-screen', 'CV ranking', 'code assistant', 'image gen'][i], rowTone: (i) => (i === 2 ? 'drop' : '') }),
      col(codeBox(PY_INV, 'python', 'inventory.py'), output(OUT_INV, { title: 'Output', tone: (i) => (i === 6 ? 'drop' : i === 7 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Risk tiers',
    title: 'Classify each system by EU AI Act risk tier',
    kind: 'Step',
    body: [
      'The EU AI Act sorts AI by risk. <strong>Prohibited</strong> practices are banned, for example social scoring, untargeted scraping of faces and emotion recognition at work or school. <strong>High-risk</strong> systems, including those in the Annex III areas of employment, credit and essential services, education and biometrics, carry heavy duties.',
      '<strong>Limited-risk</strong> systems such as chatbots and generated images have <strong>transparency</strong> duties: tell people they are dealing with AI and label generated content. Everything else is <strong>minimal</strong> risk. A simplified rule set classified 7 use cases: <strong>CV ranking and loan pre-screening as high-risk</strong>, a staff mood monitor as prohibited, and two each as limited and minimal.',
      'Your <strong>role</strong> matters too: a <strong>provider</strong> builds or sells the system and carries most duties; a <strong>deployer</strong> uses it and has lighter but real ones. The real classification needs legal review; this rule set is for learning.',
    ],
    example: { title: 'Four tiers', steps: [
      'Prohibited: stop',
      'High-risk: full duties',
      'Limited: transparency',
      'Minimal: voluntary codes',
    ] },
    note: { title: 'In practice', text: 'Classify at the level of use, not technology: the same LLM is minimal risk for drafting emails and high-risk when it ranks job applicants.' },
    plain: [
      { term: 'high-risk AI', means: 'Uses with big effects on people’s rights.', everyday: 'Heavy machinery needing a licence.', ai: 'Hiring, credit.' },
      { term: 'provider', means: 'Who builds or sells the AI system.', everyday: 'The car maker.', ai: 'Most duties.' },
      { term: 'deployer', means: 'Who uses the AI system.', everyday: 'The driver.', ai: 'Oversight, logs.' },
    ],
    lines: part(3),
    facts: [
      { label: 'High-risk', value: 'CV ranking, loan pre-screen', hot: true },
      { label: 'Prohibited', value: 'staff mood monitor' },
      { label: 'Limited', value: 'chatbot, image gen' },
      { label: 'Minimal', value: '2 systems' },
    ],
    view: () => row(
      table({ title: 'classification', cols: ['tier'],
        rows: [['limited'], ['high-risk'], ['high-risk'], ['minimal'], ['prohibited']],
        lead: (i) => ['support chatbot', 'loan pre-screen', 'CV ranking', 'code assistant', 'staff mood monitor'][i], rowTone: (i) => (i === 4 ? 'drop' : i === 1 || i === 2 ? 'hot' : '') }),
      col(codeBox(PY_TIER, 'python', 'risk_tiers.py'), output(OUT_TIER, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 1 || i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Deadlines',
    title: 'Duties and deadlines: what each tier needs, and how many days are left',
    kind: 'Step',
    body: [
      'The AI Act applies in phases. Prohibitions apply since <strong>2 Feb 2025</strong>, duties for general-purpose AI models since <strong>2 Aug 2025</strong>, and transparency duties since <strong>2 Aug 2026</strong>. The <strong>2026 AI Omnibus</strong> (published 24 July 2026) moved high-risk duties to <strong>2 Dec 2027</strong> for Annex III areas, 348 days from 19 Dec 2026, and <strong>2 Aug 2028</strong> for products under Annex I.',
      'High-risk <strong>providers</strong> need nine things, including a risk management system, data governance, technical documentation, logging, human oversight, accuracy and robustness, quality management and a conformity assessment with CE marking. <strong>Deployers</strong> use the system as instructed, assign trained oversight, keep logs and inform affected people.',
      'Fines reach <strong>35M EUR or 7%</strong> of worldwide turnover for prohibited practices and 15M EUR or 3% for most other breaches. Dates can change again, so check the official journal before planning.',
    ],
    example: { title: 'Plan backwards from the deadline', steps: [
      'Classify systems and your role',
      'Gap analysis against duties',
      'Documentation and controls',
      'Conformity assessment before the date',
    ] },
    note: { title: 'In practice', text: 'Conformity work for one high-risk system often takes many months. Teams that wait for the deadline find documentation and data lineage missing.' },
    plain: [
      { term: 'conformity assessment', means: 'Checking a system meets the rules.', everyday: 'An MOT test for a car.', ai: 'CE marking.' },
      { term: 'AI Omnibus', means: '2026 law that amended AI Act dates.', everyday: 'A rescheduled exam.', ai: '2 Dec 2027.' },
      { term: 'GPAI', means: 'General-purpose AI models.', everyday: 'An engine used in many cars.', ai: 'Since Aug 2025.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Prohibitions', value: 'since 2 Feb 2025' },
      { label: 'Annex III high-risk', value: '2 Dec 2027 (348 days)', hot: true },
      { label: 'Annex I products', value: '2 Aug 2028' },
      { label: 'Top fine', value: '35M EUR or 7%' },
    ],
    view: () => row(
      table({ title: 'EU AI Act timeline', cols: ['date', 'status'],
        rows: [['2 Feb 2025', 'in force'], ['2 Aug 2025', 'in force'], ['2 Aug 2026', 'in force'], ['2 Dec 2027', '348 days'], ['2 Aug 2028', '592 days']],
        lead: (i) => ['prohibitions', 'GPAI models', 'transparency', 'high-risk Annex III', 'high-risk Annex I'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_DATES, 'python', 'deadlines.py'), output(OUT_DATES, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 8 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Use policy',
    title: 'An acceptable-use policy as code: which AI tools may see which data',
    kind: 'Step',
    body: [
      'Most AI risk inside a company comes from everyday use of generative AI tools. An <strong>acceptable-use policy</strong> lists approved tools and the most sensitive <strong>data class</strong> each may receive, from public to secret.',
      'Written as code, the policy allowed public text in a free chatbot but <strong>blocked personal data</strong> there; allowed personal data in the <strong>enterprise LLM</strong>, whose contract forbids training on company data; <strong>blocked secrets</strong> even in the approved code assistant; and sent an unknown extension to review.',
      'A policy only works if people can follow it: give an <strong>approved option for each common task</strong>, or staff will use shadow tools. Enforce it with data-loss-prevention rules and browser controls where possible.',
    ],
    example: { title: 'Policy pieces', steps: [
      'Data classes, least to most sensitive',
      'Approved tools and their limit',
      'Request path for new tools',
      'Training and enforcement',
    ] },
    note: { title: 'In practice', text: 'Publish the approved list where people look, inside chat and the intranet, and update it monthly; a stale list pushes people back to shadow tools.' },
    plain: [
      { term: 'acceptable-use policy', means: 'Rules for using tools at work.', everyday: 'Office rules for company phones.', ai: 'Tools x data.' },
      { term: 'data class', means: 'Sensitivity label for data.', everyday: 'Public, internal, secret stamps.', ai: '5 classes.' },
      { term: 'DLP', means: 'Data loss prevention controls.', everyday: 'A guard checking bags at the exit.', ai: 'Blocks uploads.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Requests checked', value: '5' },
      { label: 'Allowed', value: '2' },
      { label: 'Personal data to free chatbot', value: 'blocked', hot: true },
      { label: 'Unknown tool', value: 'review requested' },
    ],
    view: () => row(
      table({ title: 'policy decisions', cols: ['data', 'result'],
        rows: [['public', 'allow'], ['personal', 'block'], ['personal', 'allow'], ['secret', 'block'], ['internal', 'needs review']],
        lead: (i) => ['free chatbot', 'free chatbot', 'enterprise LLM', 'code assistant', 'unknown extension'][i], rowTone: (i) => (i === 0 || i === 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_POLICY, 'python', 'use_policy.py'), output(OUT_POLICY, { title: 'Output', tone: (i) => (i === 0 || i === 2 ? 'keep' : i < 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Reviews',
    title: 'Impact assessments that route each use case to the right level of review',
    kind: 'Step',
    body: [
      'Every new AI use case gets a short <strong>impact assessment</strong>: does it decide about people, use personal data, act without a human check, face the public, rely on a vendor model you cannot inspect, or reach children or vulnerable users? Each answer adds to a score.',
      'The score and the risk tier route the case. <strong>CV ranking</strong> (high-risk, score 6) went to the <strong>full review board</strong> with a 20-working-day target; the chatbot (score 3) to a standard review; a stock forecast (score 0) to a logged self-assessment in 2 days; and the mood monitor was <strong>stopped</strong> as prohibited.',
      'Review must be <strong>proportionate</strong>: most use cases are low risk and should move fast, so the board’s time goes to the few that are not.',
    ],
    example: { title: 'Review paths', steps: [
      'Prohibited: stop',
      'High-risk or score 6+: full board',
      'Score 3 to 5: standard review',
      'Lower: logged self-assessment',
    ] },
    note: { title: 'In practice', text: 'Publish target times for each path and measure them. Slow reviews push teams to skip the process.' },
    plain: [
      { term: 'impact assessment', means: 'Questions about who could be harmed.', everyday: 'A risk form before an event.', ai: 'Score 0 to 13.' },
      { term: 'review board', means: 'Group that approves risky uses.', everyday: 'A planning committee.', ai: 'Legal, risk, security.' },
      { term: 'proportionate', means: 'Effort matched to risk.', everyday: 'No paperwork for a coffee order.', ai: '2 vs 20 days.' },
    ],
    lines: part(6),
    facts: [
      { label: 'CV ranking', value: 'full board, 20 days', hot: true },
      { label: 'Chatbot', value: 'standard, 10 days' },
      { label: 'Stock forecast', value: 'light, 2 days' },
      { label: 'Mood monitor', value: 'stopped' },
    ],
    view: () => row(
      table({ title: 'routing', cols: ['score', 'path'],
        rows: [['6', 'full board'], ['3', 'standard'], ['0', 'light'], ['2', 'stop (prohibited)']],
        lead: (i) => ['CV ranking', 'support chatbot', 'warehouse forecast', 'staff mood monitor'][i], rowTone: (i) => (i === 3 ? 'drop' : i === 0 ? 'hot' : '') }),
      col(codeBox(PY_REVIEW, 'python', 'impact_review.py'), output(OUT_REVIEW, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Vendors',
    title: 'Third-party AI: due diligence before a vendor’s AI touches your data',
    kind: 'Step',
    body: [
      'Much AI arrives inside products you buy. <strong>Vendor due diligence</strong> asks: does it train on your data by default, how long does it keep data, is there a data processing agreement, which region, is there a model or system card, an independent audit (ISO 42001 or SOC 2), incident notice in the contract, and can you export or delete data on exit?',
      'The HR vendor behind CV ranking scored <strong>0 of 10</strong>, with a red flag for <strong>training on customer data by default</strong>. The LLM API scored <strong>9</strong>, missing only incident notice within 72 hours in the contract.',
      'Buying does not remove your duties: as the <strong>deployer</strong> of a high-risk CV tool, the company still needs human oversight, logs, informing candidates and checking the vendor’s conformity.',
    ],
    example: { title: 'Vendor checklist', steps: [
      'Training on your data? Retention?',
      'DPA, region, exit terms',
      'Model card, audits',
      'Incident notice in the contract',
    ] },
    note: { title: 'In practice', text: 'Re-check vendors when they add AI features to a product you already use; many SaaS tools switch on AI features with new terms.' },
    plain: [
      { term: 'due diligence', means: 'Checking before you commit.', everyday: 'A survey before buying a house.', ai: 'Score 0 to 10.' },
      { term: 'SOC 2', means: 'An independent security audit report.', everyday: 'An inspector’s certificate.', ai: 'Vendor evidence.' },
      { term: 'red flag', means: 'A finding that blocks or needs a fix.', everyday: 'A warning sign.', ai: 'Trains on data.' },
    ],
    lines: part(7),
    facts: [
      { label: 'HR vendor', value: '0 of 10, red flag', hot: true },
      { label: 'LLM API', value: '9 of 10' },
      { label: 'Missing at LLM API', value: '72-hour incident notice' },
      { label: 'Deployer duties', value: 'still apply' },
    ],
    view: () => row(
      table({ title: 'vendor scores', cols: ['score', 'red flags'],
        rows: [['0 of 10', 'trains on customer data'], ['9 of 10', 'none']],
        lead: (i) => ['HR SaaS', 'LLM API'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_VENDOR, 'python', 'vendor_checks.py'), output(OUT_VENDOR, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Evidence',
    title: 'Evidence: a tamper-evident audit log of approvals and decisions',
    kind: 'Step',
    body: [
      'Auditors and regulators ask for <strong>evidence</strong>: who approved the impact assessment, which model version was released, which alerts fired and what was done. The AI Act requires high-risk systems to keep logs.',
      'In a <strong>hash chain</strong>, each entry’s hash covers its content and the previous hash. Four entries recorded an assessment, a release, a fairness alert and its acknowledgement. When someone edited the alert to read “fairness check passed”, verification reported the chain <strong>broken at entry 2</strong>.',
      'Store the latest hash somewhere separate, or use write-once storage such as S3 Object Lock, so nobody can quietly rewrite history.',
    ],
    example: { title: 'Evidence to keep', steps: [
      'Assessments and approvals',
      'Model versions and hashes',
      'Monitoring alerts and responses',
      'Incidents and corrective actions',
    ] },
    note: { title: 'In practice', text: 'Generate evidence from the pipeline (CI releases, monitoring alerts) rather than by hand; automatic records are complete and cheap.' },
    plain: [
      { term: 'audit trail', means: 'Record of who did what, when.', everyday: 'A visitor log at reception.', ai: '4 entries.' },
      { term: 'hash chain', means: 'Each entry locks the one before.', everyday: 'Numbered, sealed pages.', ai: 'Broken at 2.' },
      { term: 'write-once storage', means: 'Data that cannot be changed later.', everyday: 'Ink, not pencil.', ai: 'Object Lock.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Entries', value: '4' },
      { label: 'Untouched chain', value: 'intact' },
      { label: 'After editing the alert', value: 'broken at entry 2', hot: true },
      { label: 'Protect', value: 'latest hash stored apart' },
    ],
    view: () => row(
      table({ title: 'audit log', cols: ['action'],
        rows: [['assessment approved'], ['v1.3 released'], ['fairness alert 0.599'], ['alert acknowledged']],
        lead: (i) => ['2 Nov', '20 Nov', '5 Dec', '6 Dec'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_AUDIT, 'python', 'audit_log.py'), output(OUT_AUDIT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Metrics',
    title: 'Governance metrics and AI incidents: what leadership sees each month',
    kind: 'Step',
    body: [
      'Governance needs <strong>metrics</strong>: AI systems known versus registered (<strong>8 vs 5</strong>), systems with an owner (4), high-risk systems with an assessment (<strong>1 of 2</strong>), and reviews overdue for more than a year (1).',
      'An <strong>AI incident</strong> register tracks failures and their duties. A chatbot that showed one customer another’s order status is a <strong>personal data breach</strong>: under GDPR, notify the regulator within <strong>72 hours</strong> if it risks people’s rights. For high-risk systems, the AI Act requires providers to report <strong>serious incidents</strong> to the market authority, within 15 days at most.',
      'The fairness breach and the logo-like image were handled internally, with a fix and a review.',
    ],
    example: { title: 'Monthly governance report', steps: [
      'Inventory coverage and owners',
      'Assessments done, reviews overdue',
      'Incidents and their status',
      'Decisions needed from leadership',
    ] },
    note: { title: 'In practice', text: 'Link AI incidents to the normal incident process (on-call, postmortems) from 15 Observability, with extra steps for legal notices.' },
    plain: [
      { term: 'AI incident', means: 'An AI failure that caused or risked harm.', everyday: 'An accident report.', ai: '3 this month.' },
      { term: 'serious incident', means: 'AI Act term for grave harm events.', everyday: 'A reportable accident.', ai: '15 days.' },
      { term: 'KPI', means: 'Key performance indicator.', everyday: 'A dashboard gauge.', ai: '1 of 2 assessed.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Known vs registered', value: '8 vs 5' },
      { label: 'High-risk assessed', value: '1 of 2', hot: true },
      { label: 'Data breach notice', value: 'GDPR, 72 hours' },
      { label: 'Serious incident report', value: 'AI Act, 15 days' },
    ],
    view: () => row(
      table({ title: 'governance KPIs', cols: ['value'],
        rows: [['8'], ['5'], ['4'], ['1 of 2'], ['1']],
        lead: (i) => ['AI systems known', 'in the inventory', 'with an owner', 'high-risk assessed', 'reviews overdue'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_METRIC, 'python', 'governance_metrics.py'), output(OUT_METRIC, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 6 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Operating model',
    title: 'The operating model: roles, ISO/IEC 42001 and maturity',
    kind: 'Step',
    body: [
      'Clear <strong>roles</strong> keep governance moving. A <strong>RACI</strong> says who is Responsible, Accountable, Consulted and Informed for each activity: registering a system, impact assessments, releases and incidents. The system owner is accountable for the system; a governance office and a risk board support them.',
      '<strong>ISO/IEC 42001</strong> structures an AI management system in clauses 4 to 10: context, leadership and policy, planning (risks and impact assessments), support, operation, performance evaluation and improvement. It can be certified by an external auditor.',
      'A <strong>maturity check</strong> scored the example company 2.1 of 5 on average, with <strong>vendor checks</strong> weakest. Start small: inventory, owners, risk tiers and a light review path; then add evidence, vendor checks and audits.',
    ],
    example: { title: 'First 90 days', steps: [
      'Inventory and owners',
      'Risk tiers and use policy',
      'Proportionate review path',
      'Evidence, metrics, vendor checks',
    ] },
    note: { title: 'Interview tip', text: 'Cover the EU AI Act tiers and dates, NIST AI RMF and ISO/IEC 42001, provider versus deployer duties, inventories and shadow AI, acceptable-use policies, proportionate impact reviews, vendor due diligence, tamper-evident evidence, incident duties under GDPR and the AI Act, and roles with a RACI.' },
    plain: [
      { term: 'RACI', means: 'Responsible, Accountable, Consulted, Informed.', everyday: 'Who does it, who signs, who is asked, who is told.', ai: '4 activities.' },
      { term: 'management system', means: 'Policies and processes run in a cycle.', everyday: 'Plan, do, check, act.', ai: 'ISO 42001.' },
      { term: 'maturity', means: 'How developed a capability is.', everyday: 'Beginner to expert.', ai: '2.1 of 5.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Activities in RACI', value: '4' },
      { label: 'ISO 42001 clauses', value: '4 to 10' },
      { label: 'Maturity', value: '2.1 of 5' },
      { label: 'Weakest area', value: 'vendor checks', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'RACI', cols: ['accountable'],
          rows: [['system owner'], ['risk board'], ['system owner'], ['system owner']],
          lead: (i) => ['register a system', 'impact assessment', 'release a model', 'incident response'][i], rowTone: () => '' }),
        callout('Know every AI system and its owner, classify by risk and role, track duties and dates, make policies checkable, review in proportion to risk, vet vendors, keep tamper-evident evidence, and report metrics and incidents.', 'hot'),
      ),
      col(codeBox(PY_OPS, 'python', 'operating_model.py'), output(OUT_OPS, { title: 'Output', tone: (i) => (i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about AI Governance',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 3, 4, 6 and 7 come up most: EU AI Act risk tiers, its dates, governing employees’ use of AI tools, and proportionate review. Expect a follow-up asking where you would start AI governance in a company that already uses several AI tools.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe governance you helped build or would build: how you found all AI systems, how you classified them, what the review path looked like and how long it took, which vendor checks you ran, what evidence you kept, and which metrics leadership saw.' },
    view: () => row(col(...GOV_QA.slice(0, 5)), col(...GOV_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is a deadline; 2 is fines; 3 is review capacity; 4 is shadow AI; 5 is a hash chain.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'List every AI tool you or your team use at work, add owner, data and vendor, classify each with the four tiers, write a one-page acceptable-use policy with data classes, and check one vendor against the due-diligence questions.' },
    lines: part(11),
    view: () => row(
      col(...GOV_PRACTICE_CARDS),
      col(
        codeBox(GOV_PY_PRACTICE, 'python', 'practice.py'),
        output(GOV_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
