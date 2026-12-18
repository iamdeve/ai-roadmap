// 10 · Document Processing: turning raw files into clean, searchable chunks
// for RAG, built and measured for real at toy scale. The ingestion pipeline,
// parsing HTML without menus and sidebars, PDF text extraction (reading
// order, headers and footers, broken words, scanned pages), Unicode and
// layout cleaning, tables that keep their column names, heading paths,
// metadata filters for versions and permissions, exact and near-duplicate
// removal with MinHash, OCR noise and character n-grams, and keeping the
// index in sync with content hashes. 10 Chunking Strategies goes deeper on
// splitting; 07 Semantic Search has BM25, which each step uses as its test.
//
// Every output below was printed by Python 3.13 with BeautifulSoup 4.15,
// pypdf 7.4, ReportLab 5.1 and Pillow 13.0 on a 4-core CPU (run, not typed). The
// documents are a made-up help centre for a notes app, built in code: 7 web
// pages, a 3-page PDF made with ReportLab, a 24-row table and a Markdown
// guide, so nothing is downloaded. Snippets share one Python session.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_PIPELINE = String.raw`# 1. The ingestion pipeline: load, parse, clean, split, add metadata, index
import re, math, hashlib, unicodedata, io, csv, random
from collections import Counter
from bs4 import BeautifulSoup

def tok(text): return re.findall(r'[a-z0-9]+', text.lower())

class BM25:                                  # keyword search from 07 Semantic Search, used to test each step
    def __init__(self, texts, an=tok, k1=1.5, b=0.75):
        self.an, self.k1, self.b = an, k1, b
        self.docs = [Counter(an(t)) for t in texts]; self.len = [sum(d.values()) or 1 for d in self.docs]
        self.avg = sum(self.len) / len(self.len); n = len(texts)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    def scores(self, q):
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for w in self.an(q):
                f = d.get(w, 0)
                if f: s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out
    def top(self, q, k=1):
        sc = self.scores(q); return sorted(range(len(sc)), key=lambda i: -sc[i])[:k]

# A made-up help centre for a notes app: 7 web pages built from one site template
NAV = '<nav><a>Home</a> <a>Pricing</a> <a>Refunds</a> <a>Export</a> <a>Sharing</a> <a>Sync</a> <a>Security</a> <a>Account</a> <a>Contact</a></nav>'
FOOT = ('<footer>Lumen Notes help centre. Popular: pricing plans, refunds, export, sharing, sync, security, delete account. '
        'Contact support any time.</footer><div class="cookie">We use cookies to improve your experience. Accept all cookies</div>'
        '<script>window.track("page_view"); var plans = ["free", "pro", "team"];</script>')
PAGES = {
 'pricing':  ('Plans and pricing', 'The Free plan costs nothing and includes 2 GB of storage. Pro costs 8 dollars a month with 100 GB. Team costs 15 dollars per member a month with 1 TB shared.'),
 'refunds':  ('Getting your money back', 'Monthly charges can be returned within 14 days. Yearly charges can be returned within 30 days. Write to billing with your invoice number.'),
 'export':   ('Exporting notes', 'Download any notebook as Markdown, PDF or HTML. Large notebooks are zipped and emailed when ready.'),
 'sharing':  ('Sharing notebooks', 'Invite people by email as viewers or editors. A public link lets anyone with the link read the notebook.'),
 'sync':     ('Offline sync', 'Edits made offline upload when you reconnect. If two devices change the same note, both versions are kept as a conflict copy.'),
 'security': ('Keeping your account safe', 'Turn on two-factor sign-in with an authenticator app. Notes are encrypted at rest and in transit.'),
 'account':  ('Closing your account', 'Deleting your account removes all notebooks after 7 days. Export first if you want a copy.'),
}
KEYS = list(PAGES)                           # each page also shows a sidebar teasing the next two pages
ASIDE = {k: '<aside>Related articles: ' + ' '.join(f'<a>{PAGES[o][0]}</a> {PAGES[o][1].split(". ")[0]}.' for o in
         (KEYS[(i + 1) % 7], KEYS[(i + 2) % 7])) + '</aside>' for i, k in enumerate(KEYS)}
RAW = {k: f'<html><head><title>{t}</title></head><body>{NAV}<main><h1>{t}</h1><p>{body}</p></main>{ASIDE[k]}{FOOT}</body></html>'
       for k, (t, body) in PAGES.items()}

def pipeline(doc_id, html):                  # the whole idea in a few lines; the next steps go deeper on each stage
    soup = BeautifulSoup(html, 'html.parser')                       # parse
    main = soup.find('main')                                        # keep the real content only
    text = unicodedata.normalize('NFKC', main.get_text(' ', strip=True))   # clean
    title = soup.title.get_text()
    return [{'id': f'{doc_id}#0', 'text': text, 'source': f'help/{doc_id}', 'title': title,   # split (1 chunk here) + metadata
             'hash': hashlib.sha256(text.encode()).hexdigest()[:12]}]

records = [r for k, h in RAW.items() for r in pipeline(k, h)]
raw_chars = sum(len(h) for h in RAW.values()); kept = sum(len(r['text']) for r in records)
print(f'{len(RAW)} pages, {raw_chars:,} characters of HTML -> {len(records)} records, {kept:,} characters kept ({kept / raw_chars:.0%})')
print('one record:', {k: (v[:48] + '...' if k == 'text' else v) for k, v in records[1].items()})
print(f'tokens to embed (about 4 characters each): raw {raw_chars // 4:,}, kept {kept // 4:,}')`;
const OUT_PIPELINE = String.raw`7 pages, 6,142 characters of HTML -> 7 records, 944 characters kept (15%)
one record: {'id': 'refunds#0', 'text': 'Getting your money back Monthly charges can be r...', 'source': 'help/refunds', 'title': 'Getting your money back', 'hash': 'fe91fa31834f'}
tokens to embed (about 4 characters each): raw 1,535, kept 236`;
const PY_HTML = String.raw`# 2. Parsing HTML: keep the article, drop the template
QUESTIONS = [('pricing for the pro plan', 'pricing'), ('how much storage on the free plan', 'pricing'),
 ('how do refunds work for yearly charges', 'refunds'), ('return a monthly charge', 'refunds'),
 ('export a notebook as markdown', 'export'), ('share a notebook with a public link', 'sharing'),
 ('invite an editor by email', 'sharing'), ('what happens to offline edits when I reconnect', 'sync'),
 ('two devices change the same note', 'sync'), ('turn on two-factor sign-in', 'security'),
 ('are notes encrypted', 'security'), ('delete my account and notebooks', 'account')]

def naive(html):                            # regex tag stripping: keeps menus, sidebars, cookie banners and scripts
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html)).strip()
def body_text(html):                        # a real parser, but still the whole page
    return BeautifulSoup(html, 'html.parser').body.get_text(' ', strip=True)
def article(html):                          # a real parser that removes the template parts first
    soup = BeautifulSoup(html, 'html.parser')
    for t in soup(['script', 'style', 'nav', 'footer', 'aside']): t.decompose()
    for t in soup.select('.cookie'): t.decompose()
    return soup.body.get_text(' ', strip=True)

for name, fn in [('regex strip', naive), ('parser, whole body', body_text), ('parser, article only', article)]:
    texts = [fn(RAW[k]) for k in KEYS]; index = BM25(texts)
    hits = sum(KEYS[index.top(q)[0]] == gold for q, gold in QUESTIONS)
    print(f'{name:21} {sum(map(len, texts)) / len(texts):5.0f} chars a page   top-1 right {hits}/{len(QUESTIONS)}')
print('regex strip still has:', [w for w in ('window.track', 'Accept all cookies', 'Related articles') if w in naive(RAW['pricing'])])`;
const OUT_HTML = String.raw`regex strip             638 chars a page   top-1 right 5/12
parser, whole body      555 chars a page   top-1 right 7/12
parser, article only    135 chars a page   top-1 right 12/12
regex strip still has: ['window.track', 'Accept all cookies', 'Related articles']`;
const PY_PDF = String.raw`# 3. PDFs: text comes out in drawing order, with headers, footers and broken words
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image, ImageDraw
from pypdf import PdfReader

def make_pdf():                              # a 3-page admin guide, built the way many real PDFs are
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=(612, 792))
    def frame(n):
        c.setFont('Helvetica', 9); c.drawString(72, 760, 'Lumen Notes Admin Guide - version 3')
        c.drawString(270, 40, f'Page {n} of 3'); c.setFont('Helvetica', 11)
    frame(1)
    for y, line in zip(range(700, 600, -16), ['Workspaces', 'Admins can create shared work-', 'spaces for each team. Every work-',
                                              'space has its own storage limit and', 'its own list of members.']):
        c.drawString(72, y, line)
    c.showPage(); frame(2)
    left = ['Roles', 'Owners manage billing.', 'Editors change notes.', 'Viewers only read.']
    right = ['Audit log', 'Every sign-in is logged.', 'Logs are kept 90 days.', 'Export logs as CSV.']
    for y, l, r in zip(range(700, 600, -16), left, right):   # two columns, drawn row by row
        c.drawString(72, y, l); c.drawString(330, y, r)
    c.showPage(); frame(3)
    img = Image.new('L', (900, 120), 255); d = ImageDraw.Draw(img)        # a scanned page: a picture of text
    d.text((10, 20), 'Single sign-on: connect Okta or Azure AD under Settings.', fill=0)
    c.drawImage(ImageReader(img), 72, 560, width=468, height=62)
    c.showPage(); c.save(); return buf.getvalue()

pdf = make_pdf(); reader = PdfReader(io.BytesIO(pdf))
pages = [p.extract_text() for p in reader.pages]
print(f'{len(pdf):,} bytes, {len(pages)} pages; characters per page: {[len(t) for t in pages]}')
print('page 1 as extracted:'); print('\n'.join('  | ' + l for l in pages[0].splitlines()))
print('page 2 first lines:', ' / '.join(pages[1].splitlines()[1:4]))

def by_columns(page, split_x=300):          # use each piece's position: left column top to bottom, then the right one
    bits = []
    page.extract_text(visitor_text=lambda t, cm, tm, fd, fs: t.strip() and bits.append((tm[4] >= split_x, -tm[5], t.strip())))
    return [t for _, _, t in sorted(bits)]
cols = [t for t in by_columns(reader.pages[1]) if not t.startswith(('Lumen Notes', 'Page '))]
print('page 2 by position:', ' / '.join(cols))
print('page 3 text layer:', repr(pages[2]), '-> only the header and footer; the body needs OCR')`;
const OUT_PDF = String.raw`4,351 bytes, 3 pages; characters per page: [184, 195, 48]
page 1 as extracted:
  | Lumen Notes Admin Guide - version 3
  | Page 1 of 3
  | Workspaces
  | Admins can create shared work-
  | spaces for each team. Every work-
  | space has its own storage limit and
  | its own list of members.
page 2 first lines: Page 2 of 3 / Roles Audit log / Owners manage billing. Every sign-in is logged.
page 2 by position: Roles / Owners manage billing. / Editors change notes. / Viewers only read. / Audit log / Every sign-in is logged. / Logs are kept 90 days. / Export logs as CSV.
page 3 text layer: 'Lumen Notes Admin Guide - version 3\nPage 3 of 3\n' -> only the header and footer; the body needs OCR`;
const PY_CLEAN = String.raw`# 4. Cleaning: Unicode, broken words and repeated page furniture
pasted = ('Large \ufb01les over 2\u00a0GB are split into parts. Use the \u201c\ufb02at\u201d export for of\ufb02ine '
          'reading. Batches hold up to \uff11\uff10\uff10 notes.\u200b Re\u00admove old notes \ufb01rst.')
doc_pages = pages[:2] + [pasted]           # two PDF pages plus text pasted from a word processor

def furniture(pages, share=0.6):            # lines (digits ignored) found on most pages: headers, footers, page numbers
    seen = Counter(l for p in pages for l in {re.sub(r'\d+', '#', x.strip()) for x in p.splitlines()})
    return {l for l, c in seen.items() if c >= share * len(pages) and l}

def clean(pages):
    junk = furniture(pages); out = []
    for p in pages:
        p = unicodedata.normalize('NFKC', p)                           # ligatures, full-width digits, no-break spaces
        p = re.sub('[\u00ad\u200b\u200c\u200d\ufeff]', '', p)         # soft hyphens and invisible characters
        lines = [l for l in p.splitlines() if re.sub(r'\d+', '#', l.strip()) not in junk]
        p = '\n'.join(lines)
        p = re.sub(r'(\w)-\n([a-z])', r'\1\2', p)                       # work-\nspaces -> workspaces
        out.append(re.sub(r'\s+', ' ', p).strip())
    return out

cleaned = clean(doc_pages)
print('removed as page furniture:', sorted(furniture(doc_pages)))
print('page 1 cleaned:', cleaned[0])
print('pasted cleaned:', cleaned[2])
terms = ['workspace', 'files', 'flat', 'offline', '100', 'remove', 'first']
before = set(tok(' '.join(doc_pages))); after = set(tok(' '.join(cleaned)))
for t in terms: print(f'  {t:10} found before: {t in before!s:5}  after: {t in after}')
print(f'search terms found: before {sum(t in before for t in terms)}/{len(terms)}, after {sum(t in after for t in terms)}/{len(terms)}')`;
const OUT_CLEAN = String.raw`removed as page furniture: ['Lumen Notes Admin Guide - version #', 'Page # of #']
page 1 cleaned: Workspaces Admins can create shared workspaces for each team. Every workspace has its own storage limit and its own list of members.
pasted cleaned: Large files over 2 GB are split into parts. Use the “flat” export for offline reading. Batches hold up to 100 notes. Remove old notes first.
  workspace  found before: False  after: True
  files      found before: False  after: True
  flat       found before: False  after: True
  offline    found before: False  after: True
  100        found before: False  after: True
  remove     found before: False  after: True
  first      found before: False  after: True
search terms found: before 0/7, after 7/7`;
const PY_TABLES = String.raw`# 5. Tables: a chunk must still say what each number means
random.seed(0)
CITIES = ['Dublin', 'Frankfurt', 'Paris', 'Stockholm', 'Milan', 'Madrid', 'Warsaw', 'Zurich', 'Virginia', 'Ohio', 'Oregon',
          'Montreal', 'Toronto', 'Tokyo', 'Osaka', 'Seoul', 'Singapore', 'Jakarta', 'Mumbai', 'Sydney', 'Melbourne',
          'Johannesburg', 'Bahrain', 'Santiago']
HEAD = ['region', 'city', 'price_per_gb', 'backup_days']
ROWS = [[f'r{i + 1:02}', c, f'0.0{random.randint(18, 39)}', str(random.choice([7, 14, 30, 35, 90]))] for i, c in enumerate(CITIES)]

def flat(rows, size=8):                      # what PDF text extraction gives: one header line, then cells; split every 8 rows
    lines = [' '.join(HEAD)] + [' '.join(r) for r in rows]
    return ['\n'.join(lines[i:i + size]) for i in range(0, len(lines), size)]
def markdown(rows, size=8):                  # a Markdown table, header repeated at the top of every chunk
    head = '| ' + ' | '.join(HEAD) + ' |\n|' + '---|' * len(HEAD)
    return [head + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows[i:i + size]) for i in range(0, len(rows), size)]
def sentences(rows):                         # one self-contained sentence per row
    return [f'Region {r[0]} ({r[1]}): storage costs {r[2]} dollars per GB a month and backups are kept {r[3]} days.' for r in rows]

def read(chunk, city, col):                  # a strict reader: answer only if the chunk itself says which column is which
    lines = [l.strip('| ') for l in chunk.splitlines() if l.strip() and not l.startswith('|-')]
    if lines[0].startswith('Region'):
        m = re.search(rf'\({city}\).*?(\d[\d.]*) dollars.*?kept (\d+) days', chunk)
        return m and m.group(1 if col == 'price_per_gb' else 2)
    head = re.split(r'[ |]+', lines[0])
    if col not in head: return None          # numbers without a header: we cannot tell price from days
    for l in lines[1:]:
        cells = re.split(r'[ |]+', l)
        if city in cells: return cells[head.index(col)]

qs = [(c, 'backup_days' if i % 2 else 'price_per_gb') for i, c in enumerate(CITIES)]
truth = {(r[1], col): r[HEAD.index(col)] for r in ROWS for col in HEAD[2:]}
for name, chunks in [('flat text', flat(ROWS)), ('Markdown, header repeated', markdown(ROWS)), ('one sentence per row', sentences(ROWS))]:
    index = BM25(chunks); right = 0
    for city, col in qs:
        q = f'{col.replace("_", " ")} {city}'
        right += read(chunks[index.top(q)[0]], city, col) == truth[(city, col)]
    has_head = sum(('region' in c.split('\n')[0].lower()) for c in chunks)
    print(f'{name:26} {len(chunks):2} chunks, {has_head:2} with column names, ~{sum(map(len, chunks)) // 4:4} tokens, answered {right}/{len(qs)}')
print('flat chunk 2 starts:', flat(ROWS)[1].splitlines()[0], '  <- 0.0xx or days?')`;
const OUT_TABLES = String.raw`flat text                   4 chunks,  1 with column names, ~ 132 tokens, answered 7/24
Markdown, header repeated   3 chunks,  3 with column names, ~ 232 tokens, answered 24/24
one sentence per row       24 chunks, 24 with column names, ~ 562 tokens, answered 24/24
flat chunk 2 starts: r08 Zurich 0.027 14   <- 0.0xx or days?`;
const PY_STRUCTURE = String.raw`# 6. Structure: keep headings and pass them down to every chunk
GUIDE = '''# Billing
## Invoices
A PDF is emailed on the first day of each month.
Past ones are listed under Settings, Billing.
## Refunds
### Monthly plans
You can ask within 14 days of the charge.
### Yearly plans
You can ask within 30 days. After that we pay back the unused months.
## Taxes
VAT is added for customers in the EU.
# Security
## Two-factor sign-in
Scan the code with an authenticator app, then type the 6 digits.
## Encryption
Everything is encrypted at rest with AES-256.
# Teams
## Seats
Each member uses one seat. Removing a member frees the seat at once.
## Roles
Owners pay, editors write, viewers read.'''

def split_markdown(md):                     # one chunk per paragraph, remembering the heading path above it
    path, chunks = [], []
    for line in md.splitlines():
        m = re.match(r'(#+) (.*)', line)
        if m:
            level = len(m.group(1)); path = path[:level - 1] + [m.group(2)]
        elif line.strip():
            chunks.append({'path': ' > '.join(path), 'text': line.strip()})
    return chunks

chunks = split_markdown(GUIDE)
print(f'{len(chunks)} chunks; e.g. {chunks[3]}')
QS = [('refund window for yearly plans', 'Yearly plans'), ('refund for a monthly plan', 'Monthly plans'),
      ('where are old invoices', 'Invoices'), ('tax for EU customers', 'Taxes'), ('set up two-factor', 'Two-factor sign-in'),
      ('how is data encrypted', 'Encryption'), ('remove a member from a team seat', 'Seats'), ('team roles', 'Roles'),
      ('billing refund after 30 days', 'Yearly plans'), ('security encryption at rest', 'Encryption')]
for name, texts in [('paragraph only', [c['text'] for c in chunks]),
                    ('heading path + paragraph', [c['path'] + ': ' + c['text'] for c in chunks])]:
    index = BM25(texts)
    hits = sum(chunks[index.top(q)[0]]['path'].endswith(gold) for q, gold in QS)
    print(f'{name:25} top-1 right {hits}/{len(QS)}')`;
const OUT_STRUCTURE = String.raw`9 chunks; e.g. {'path': 'Billing > Refunds > Yearly plans', 'text': 'You can ask within 30 days. After that we pay back the unused months.'}
paragraph only            top-1 right 6/10
heading path + paragraph  top-1 right 9/10`;
const PY_META = String.raw`# 7. Metadata: versions, permissions and filtering before ranking
CHUNKS = [dict(text=r['text'], source=r['source'], status='current', updated='2026-11-02', groups={'everyone'}) for r in records]
CHUNKS += [
 dict(text='Refund policy 2023: a refund on a yearly plan is possible within 7 days. Refund requests go to billing.',
      source='policy/refunds-v1', status='archived', updated='2023-01-10', groups={'everyone'}),
 dict(text='Refund policy 2024: a yearly plan refund is possible within 14 days of the yearly charge. Ask billing for a refund.',
      source='policy/refunds-v2', status='archived', updated='2024-05-20', groups={'everyone'}),
 dict(text='Refund policy 2026: yearly plans can be returned within 30 days; after that we pay back unused months.',
      source='policy/refunds-v3', status='current', updated='2026-03-01', groups={'everyone'}),
 dict(text='Salary bands for engineers: level 1 to level 5, reviewed each April. Do not share outside HR.',
      source='hr/salary-bands', status='current', updated='2026-04-01', groups={'hr'}),
]
index = BM25([c['text'] for c in CHUNKS])

def search(q, k=3, user_groups=None, pre=True):
    ok = lambda c: c['status'] == 'current' and (user_groups is None or c['groups'] & user_groups)
    order = index.top(q, len(CHUNKS))
    if pre:  return [CHUNKS[i] for i in order if ok(CHUNKS[i])][:k]          # filter first, then take the top k
    return [CHUNKS[i] for i in order[:k] if ok(CHUNKS[i])]                     # top k first, then filter

q = 'yearly plan refund within how many days'
print('no filter, top 3:      ', [c['source'] for c in [CHUNKS[i] for i in index.top(q, 3)]])
print('filter after top 3:    ', [c['source'] for c in search(q, pre=False)])
print('filter before ranking: ', [c['source'] for c in search(q, pre=True)])
agent = {'everyone', 'support'}
print('support agent, salary, no access check:', [c['source'] for c in [CHUNKS[i] for i in index.top('salary bands for engineers', 1)]])
print('support agent, salary, with groups:    ', [c['source'] for c in search('salary bands for engineers', 1, agent)])`;
const OUT_META = String.raw`no filter, top 3:       ['policy/refunds-v2', 'policy/refunds-v1', 'policy/refunds-v3']
filter after top 3:     ['policy/refunds-v3']
filter before ranking:  ['policy/refunds-v3', 'help/refunds', 'help/pricing']
support agent, salary, no access check: ['hr/salary-bands']
support agent, salary, with groups:     ['help/pricing']`;
const PY_DEDUP = String.raw`# 8. Duplicates: exact hashes and MinHash for near-copies
base = {r['source']: r['text'] for r in records}
corpus = list(base.items())
corpus += [('help/refunds?utm=mail', base['help/refunds'])]                                   # same page, another URL
corpus += [('blog/refunds-2026', 'Getting your money back. ' + base['help/refunds'] + ' Updated March 2026.'),
           ('kb/refunds-copy', base['help/refunds'].replace('Write to billing', 'Email billing') + ' Last reviewed by support.'),
           ('help/Refunds', base['help/refunds'].upper())]                                     # case only
corpus += [('kb/sync-old', base['help/sync'].replace('both versions are kept', 'the newest version wins'))]   # a real change

def shingles(text, n=3):
    w = tok(text); return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}
def minhash(text, k=64):                    # k seeded hashes; keep the smallest value of each
    return [min(int.from_bytes(hashlib.blake2b(f'{s}|{x}'.encode(), digest_size=8).digest(), 'big') for x in shingles(text))
            for s in range(k)]
def jaccard(a, b): return len(a & b) / len(a | b)

seen_hash, kept, sigs = {}, [], []
for src, text in corpus:
    h = hashlib.sha256(' '.join(tok(text)).encode()).hexdigest()      # normalise first: case, spacing, punctuation
    if h in seen_hash: print(f'exact copy  {src:22} of {seen_hash[h]}'); continue
    seen_hash[h] = src; sig = minhash(text)
    near = [(sum(a == b for a, b in zip(sig, s2)) / len(sig), s) for s, s2 in sigs]
    best = max(near, default=(0, ''))
    if best[0] >= 0.6:                   # threshold: tune it on pairs you have labelled
        print(f'near copy   {src:22} of {best[1]:13} MinHash {best[0]:.2f}, true Jaccard {jaccard(shingles(text), shingles(dict(corpus)[best[1]])):.2f}')
        continue
    sigs.append((src, sig)); kept.append((src, text))
print(f'{len(corpus)} documents -> {len(kept)} kept; kb/sync-old is kept: it says the opposite of help/sync, '
      f'so it needs a version rule (step 7), not dedup')
q = 'refunds for yearly charges'
for name, docs in [('before', corpus), ('after', kept)]:
    top = [docs[i][0] for i in BM25([t for _, t in docs]).top(q, 4)]
    print(f'top 4 {name}: {top}')`;
const OUT_DEDUP = String.raw`exact copy  help/refunds?utm=mail  of help/refunds
near copy   blog/refunds-2026      of help/refunds  MinHash 0.86, true Jaccard 0.81
near copy   kb/refunds-copy        of help/refunds  MinHash 0.72, true Jaccard 0.62
exact copy  help/Refunds           of help/refunds
12 documents -> 8 kept; kb/sync-old is kept: it says the opposite of help/sync, so it needs a version rule (step 7), not dedup
top 4 before: ['help/refunds', 'help/refunds?utm=mail', 'help/Refunds', 'kb/refunds-copy']
top 4 after: ['help/refunds', 'help/pricing', 'help/export', 'help/sharing']`;
const PY_OCR = String.raw`# 9. Scanned pages: OCR mistakes break words, character n-grams survive
CONFUSE = {'o': '0', 'l': '1', 'i': 'l', 'e': 'c', 'm': 'rn', 's': '5', 'a': 'o', 'n': 'h', 'g': 'q', 'b': 'h'}
def ocr_noise(text, rate, rng):              # each word has a 'rate' chance of one misread letter
    words = text.split()
    for j, w in enumerate(words):
        spots = [p for p, ch in enumerate(w) if ch in CONFUSE]
        if spots and rng.random() < rate:
            p = rng.choice(spots); words[j] = w[:p] + CONFUSE[w[p]] + w[p + 1:]
    return ' '.join(words)
def grams(text, n=3):                        # character 3-grams inside each word: 'refund' -> ' re', 'ref', 'efu', ...
    return [f' {w} '[i:i + n] for w in tok(text) for i in range(len(w) + 3 - n)]

docs = [article(RAW[k]) for k in KEYS] + [c['path'] + ': ' + c['text'] for c in chunks] + sentences(ROWS)
golds = [(q, KEYS.index(g)) for q, g in QUESTIONS] + \
        [(q, 7 + next(i for i, c in enumerate(chunks) if c['path'].endswith(g))) for q, g in QS]
print(f'{len(docs)} chunks, {len(golds)} questions; sample at 20%:', ocr_noise(docs[2], 0.2, random.Random(1))[:70])
for rate in (0.0, 0.05, 0.1, 0.2, 0.3):
    res = {'words': 0, '3-grams': 0}
    for seed in range(20):
        noisy = [ocr_noise(d, rate, random.Random(seed * 100 + i)) for i, d in enumerate(docs)]
        for name, an in (('words', tok), ('3-grams', grams)):
            index = BM25(noisy, an=an)
            res[name] += sum(index.top(q)[0] == g for q, g in golds)
    total = 20 * len(golds)
    print(f'{rate:4.0%} of words misread   top-1 right: words {res["words"] / total:5.1%}   3-grams {res["3-grams"] / total:5.1%}')`;
const OUT_OCR = String.raw`40 chunks, 22 questions; sample at 20%: Exp0rting notes Download any notebook as Morkdown, PDF or HTML. Large 
  0% of words misread   top-1 right: words 86.4%   3-grams 86.4%
  5% of words misread   top-1 right: words 82.7%   3-grams 86.6%
 10% of words misread   top-1 right: words 80.5%   3-grams 86.6%
 20% of words misread   top-1 right: words 73.9%   3-grams 86.1%
 30% of words misread   top-1 right: words 70.0%   3-grams 83.2%`;
const PY_SYNC = String.raw`# 10. Keeping the index in sync: content hashes, upserts and deletes
rng = random.Random(7)
docs = {d: [f'doc {d} part {j} v0' for j in range(rng.randint(3, 9))] for d in range(1000)}
def h(text): return hashlib.sha256(text.encode()).hexdigest()[:16]
def current_keys(docs): return {f'{d}:{j}:{h(t)}' for d, parts in docs.items() for j, t in enumerate(parts)}

full_embedded = 0; append_idx = set(); sync_idx = set(); append_embedded = sync_embedded = 0
next_id = 1000
for day in range(30):
    if day:                                  # a day of changes: 2% edited (one part each), 0.5% deleted, 1% new
        ids = list(docs)
        for d in rng.sample(ids, 20):
            j = rng.randrange(len(docs[d])); docs[d][j] = docs[d][j].rsplit(' v', 1)[0] + f' v{day}'
        for d in rng.sample(ids, 5): del docs[d]
        for _ in range(10): docs[next_id] = [f'doc {next_id} part {j} v0' for j in range(rng.randint(3, 9))]; next_id += 1
    now = current_keys(docs)
    full_embedded += len(now)                                    # A: re-embed everything every night
    append_embedded += len(now - append_idx); append_idx |= now  # B: add new chunks, never delete
    add, drop = now - sync_idx, sync_idx - now                   # C: compare hashes, upsert and delete
    sync_embedded += len(add); sync_idx = (sync_idx | add) - drop

tokens_per_chunk, price = 500, 0.02                              # example price in dollars per million tokens
print(f'after 30 days: {len(docs):,} documents, {len(current_keys(docs)):,} live chunks')
for name, n, idx in [('A full re-index nightly', full_embedded, current_keys(docs)), ('B append only', append_embedded, append_idx),
                     ('C hash sync', sync_embedded, sync_idx)]:
    stale = len(idx - current_keys(docs))
    print(f'{name:24} embedded {n:7,} chunks  cost {n * tokens_per_chunk / 1e6 * price:6.2f} dollars  stale chunks {stale:5,}')`;
const OUT_SYNC = String.raw`after 30 days: 1,145 documents, 6,796 live chunks
A full re-index nightly  embedded 189,532 chunks  cost   1.90 dollars  stale chunks     0
B append only            embedded   8,177 chunks  cost   0.08 dollars  stale chunks 1,381
C hash sync              embedded   8,177 chunks  cost   0.08 dollars  stale chunks     0`;
const DOC_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. Boilerplate cost: 50,000 pages, 1,800 tokens each as raw text, 650 tokens of real content
pages, raw, real = 50_000, 1_800, 650
price = 0.02                                          # example: dollars per million embedding tokens
waste = pages * (raw - real)
print(f'P1 wasted tokens {waste:,} ({(raw - real) / raw:.0%} of each page), wasted embedding cost {waste / 1e6 * price:.2f} dollars per full index')

# P2. Find page furniture: lines (digits replaced) that appear on at least 60% of pages
page_lines = [['ACME Handbook', 'Leave policy', 'Page 1'], ['ACME Handbook', 'Sick days', 'Page 2'],
              ['Travel rules', 'Page 3'], ['ACME Handbook', 'Expenses', 'Page 4'], ['ACME Handbook', 'Laptops', 'Page 5']]
def mask(line): return ''.join('#' if ch.isdigit() else ch for ch in line)
counts = {}
for p in page_lines:
    for l in set(mask(x) for x in p): counts[l] = counts.get(l, 0) + 1
print('P2 furniture:', sorted(l for l, c in counts.items() if c >= 0.6 * len(page_lines)))

# P3. Jaccard similarity of 3-word shingles, by hand
def sh(t): w = t.lower().split(); return {' '.join(w[i:i + 3]) for i in range(len(w) - 2)}
a = 'refunds are possible within 30 days of the charge'
b = 'refunds are possible within 14 days of the charge'
A, B = sh(a), sh(b)
print(f'P3 shingles {len(A)} and {len(B)}, shared {len(A & B)}, union {len(A | B)}, Jaccard {len(A & B) / len(A | B):.2f}')

# P4. Re-embedding a month: 20,000 documents x 8 chunks, 3% of documents change a day, one chunk each
docs, per, changed = 20_000, 8, 0.03
full = docs * per * 30
incremental = int(docs * changed) * 1 * 30
print(f'P4 nightly full: {full:,} chunks a month; hash sync: {incremental:,} ({full // incremental}x fewer)')

# P5. Turn a CSV row into a self-contained sentence
header = ['plan', 'price_usd', 'storage', 'seats']
rows = [['Free', '0', '2 GB', '1'], ['Pro', '8', '100 GB', '1'], ['Team', '15', '1 TB', '50']]
def row_to_text(h, r): return '; '.join(f'{k.replace("_", " ")}: {v}' for k, v in zip(h, r)) + '.'
for r in rows: print('P5', row_to_text(header, r))`;
const DOC_OUT_PRACTICE = String.raw`P1 wasted tokens 57,500,000 (64% of each page), wasted embedding cost 1.15 dollars per full index
P2 furniture: ['ACME Handbook', 'Page #']
P3 shingles 7 and 7, shared 4, union 10, Jaccard 0.40
P4 nightly full: 4,800,000 chunks a month; hash sync: 18,000 (266x fewer)
P5 plan: Free; price usd: 0; storage: 2 GB; seats: 1.
P5 plan: Pro; price usd: 8; storage: 100 GB; seats: 1.
P5 plan: Team; price usd: 15; storage: 1 TB; seats: 50.`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the ingestion pipeline', PY_PIPELINE],
  ['parsing HTML', PY_HTML],
  ['PDF text extraction', PY_PDF],
  ['cleaning text', PY_CLEAN],
  ['tables', PY_TABLES],
  ['heading paths', PY_STRUCTURE],
  ['metadata filters', PY_META],
  ['duplicates and MinHash', PY_DEDUP],
  ['OCR noise', PY_OCR],
  ['keeping the index in sync', PY_SYNC],
  ['practice: solutions', DOC_PY_PRACTICE],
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

const DOC_QA = [
  card('1. What is document processing in a RAG system, and why does it matter?', 'It is everything between a raw file and a searchable chunk: load, parse, clean, split, add metadata, embed and index, then keep it in sync. Retrieval can only find what this stage kept, in the shape it kept it. In our help centre, ingesting the whole HTML page got 5 of 12 questions right; ingesting only the article got 12 of 12 (steps 1–2). Most RAG quality problems start here, not in the model.'),
  card('2. How do you extract text from HTML pages?', 'Use a real parser (BeautifulSoup, lxml, trafilatura), not regex. Remove script, style, nav, footer, sidebars and cookie banners, keep the main article and its headings, and keep the title and URL as metadata. Repeated menus and “related articles” sidebars put the same words on every page, so the wrong page wins: parser on the whole body 7/12, article only 12/12 (step 2).'),
  card('3. What goes wrong when you extract text from PDFs?', 'A PDF stores positioned text, not paragraphs. Extraction follows drawing order, so two columns can interleave; headers, footers and page numbers repeat on every page; words break with hyphens across lines; tables lose their structure; and scanned pages have no text layer at all. Use positions (or a layout-aware parser) for reading order, keep the page number for citations, and send pages with no text to OCR (step 3).'),
  card('4. What cleaning steps do you apply before chunking?', 'Unicode NFKC normalisation (ligatures like ﬁ, full-width digits, no-break spaces), removing soft hyphens and invisible characters, joining words split by line-end hyphens, dropping lines that repeat on most pages, and collapsing whitespace. On our sample, search terms found went from 0/7 to 7/7 (step 4). Keep cleaning light: lower-casing or removing stop words belongs in the search index, not in the text the LLM reads.'),
  card('5. How do you handle tables in RAG?', 'Never let a chunk hold numbers without their column names. Either keep the table as Markdown and repeat the header in every chunk, or turn each row into a sentence with the column names in it. Plain extracted text answered 7 of 24 questions; both of those answered 24 of 24. Row sentences cost more tokens (562 against 232) but retrieve more precisely. For large numeric tables, a SQL or spreadsheet tool often beats RAG (step 5).'),
  card('6. Why keep the document structure, such as headings?', 'A paragraph often relies on its heading for meaning: “You can ask within 30 days” is about refunds only because of the heading above it. Split along structure and prepend the heading path (Billing > Refunds > Yearly plans) to each chunk. Top-1 retrieval went from 6/10 to 9/10 (step 6). The path is also useful metadata for filters and citations.'),
  card('7. What metadata do you store with each chunk, and how is it used?', 'Source and URL, title, section path, page number, dates, version or status, language, document type and access groups. It powers citations, freshness rules and filters. Filter before ranking, not after: taking the top 3 and then dropping archived versions left 1 result; filtering first gave 3 (step 7).'),
  card('8. How do you stop a RAG system leaking documents a user should not see?', 'Store access groups on every chunk at ingestion time, copied from the source system, and filter on the user’s groups inside the search query itself, never by asking the LLM to ignore results. Without the check a support agent got the HR salary page; with it, they did not (step 7). Re-sync permissions when they change, and add a minimum score so weak matches are not shown.'),
  card('9. How do you deal with duplicate documents?', 'Exact copies: hash the normalised text (SHA-256) and keep one, with the other URLs as metadata. Near copies: compare shingles with Jaccard, using MinHash to estimate it at scale, plus a tuned threshold. Our top 4 for a refunds question held 4 copies of one page before dedup and 4 different pages after. Similar but contradictory versions are not duplicates: settle those with version metadata (step 8).'),
  card('10. How do you keep the index up to date as documents change?', 'Give each chunk a stable ID and a content hash. On each run, embed only chunks whose hash is new and delete chunks that no longer exist (upsert plus delete). Over 30 days that embedded 8,177 chunks instead of 189,532 for nightly full rebuilds; appending without deletes left 1,381 stale chunks that could still answer questions (step 10). Use change events or modified dates to find which documents to check.'),
];

const DOC_PRACTICE_CARDS = [
  card('P1. Boilerplate cost', 'A site has 50,000 pages. Each is 1,800 tokens as raw text but only 650 tokens of real content. How many tokens of junk would you embed, and what would that cost at 0.02 dollars per million tokens?'),
  card('P2. Page furniture', 'Five pages have these lines: [ACME Handbook, Leave policy, Page 1], [ACME Handbook, Sick days, Page 2], [Travel rules, Page 3], [ACME Handbook, Expenses, Page 4], [ACME Handbook, Laptops, Page 5]. Which lines are on at least 60% of pages once digits are masked?'),
  card('P3. Jaccard by hand', 'Using 3-word shingles, how similar are “refunds are possible within 30 days of the charge” and the same sentence with 14 days? Would a 0.8 near-duplicate threshold merge them, and should it?'),
  card('P4. Incremental re-indexing', '20,000 documents of 8 chunks; 3% of documents change each day, one chunk each. How many chunks are embedded in 30 days with a nightly full rebuild, and with hash-based sync?'),
  card('P5. Rows to sentences', 'Write a function that turns a header and a row (plan, price_usd, storage, seats) into one self-contained line of text, and run it on three plans.'),
  card('Say it out loud', 'In one minute: “Walk me through how you would ingest a company’s PDFs, web pages and spreadsheets into a RAG system, and what you would check before trusting the answers.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '10-document-processing',
  code,
  factsTitle: 'Document processing',
  factsFoot: 'RAG can only find what ingestion kept, in the shape it kept it. Parse the real content out of HTML and PDFs, clean Unicode and page furniture, keep tables and headings meaningful, store metadata for versions and permissions, remove duplicates, and sync the index with content hashes.',
  steps: [
  {
    label: 'Pipeline',
    title: 'From raw files to searchable chunks',
    kind: 'Concept',
    body: [
      'A RAG system answers from <strong>chunks</strong>: small pieces of your documents, each with an embedding and some metadata. <strong>Document processing</strong> (also called ingestion) is how raw files become those chunks: <strong>load</strong> the file, <strong>parse</strong> it into text and structure, <strong>clean</strong> it, <strong>split</strong> it, add <strong>metadata</strong>, then <strong>embed and index</strong> it. Later it must also stay in <strong>sync</strong> as files change.',
      'It matters because retrieval can only find what this stage kept, in the shape it kept it. If a price lost its column name or a page is full of menu text, no embedding model or prompt will fix it later. In practice most bad RAG answers trace back to ingestion.',
      'Our toy data is a made-up help centre for a notes app. Its 7 web pages are 6,142 characters of HTML, but only <strong>944 characters (15%)</strong> are the articles themselves. The rest is menus, sidebars, a cookie banner and script, which you would pay to embed and which would confuse search. The small pipeline here keeps only the article and stores a record with an ID, source, title and content hash.',
    ],
    example: { title: 'An ingestion pipeline', steps: [
      'Load: files, web pages, databases, APIs.',
      'Parse and clean: text, headings, tables.',
      'Split and add metadata: source, page, date, access.',
      'Embed, index, and re-sync on changes.',
    ] },
    note: { title: 'In AI', text: 'Tools for this stage include Unstructured, LlamaParse, Docling, Apache Tika, PyMuPDF and pypdf for PDFs, BeautifulSoup and trafilatura for HTML, and the loaders in LangChain and LlamaIndex. They all do the same jobs shown in this lesson.' },
    plain: [
      { term: 'ingestion', means: 'Turning raw files into indexed chunks a RAG system can search.', everyday: 'Sorting and labelling papers before filing them.', ai: 'The offline half of RAG.' },
      { term: 'chunk', means: 'A small piece of a document that is embedded and retrieved on its own.', everyday: 'One index card cut from a long book.', ai: 'Text + vector + metadata.' },
      { term: 'boilerplate', means: 'Text repeated on every page that is not the content: menus, footers, banners.', everyday: 'The letterhead on every sheet of a letter.', ai: 'Remove before indexing.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Raw HTML', value: '6,142 characters' },
      { label: 'Real content', value: '944 characters (15%)', hot: true },
      { label: 'Tokens to embed', value: '1,535 → 236' },
      { label: 'Record', value: 'id, text, source, title, hash' },
    ],
    view: () => row(
      table({ title: '7 help pages', cols: ['characters', 'about tokens'],
        rows: [['6,142', '1,535'], ['944', '236']], lead: (i) => ['raw HTML', 'article only'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_PIPELINE, 'python', 'pipeline.py'), output(OUT_PIPELINE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'HTML',
    title: 'Parsing HTML: keep the article, drop the template',
    kind: 'Step',
    body: [
      'Web pages are mostly <strong>template</strong>: a menu, a footer, a “related articles” sidebar, a cookie banner, scripts. Stripping tags with a regex keeps all of it as text. Even a real parser keeps it if you take the whole &lt;body&gt;. The fix is to parse with a real HTML parser and <strong>remove the template parts first</strong> (script, style, nav, footer, aside, banners), then keep the main article and its headings.',
      'We asked 12 questions and checked whether keyword search (BM25 from 07 Semantic Search) put the right page first. Regex stripping got <strong>5/12</strong>, the parser on the whole body <strong>7/12</strong>, the article only <strong>12/12</strong>. The sidebars were the worst part: each page teased two other pages, so the refunds sentence sat on the pricing page too.',
      'The menu does a quieter kind of damage. Words like “pricing” and “refunds” appear on every page, so search treats them as common and stops trusting them. On real sites, tools like trafilatura or readability find the main content for you; for your own sites, select the article element directly.',
    ],
    example: { title: 'HTML extraction', steps: [
      'Parse with BeautifulSoup or lxml, never regex.',
      'Remove script, style, nav, footer, aside, banners.',
      'Keep the main article and its headings.',
      'Store the title and URL as metadata.',
    ] },
    note: { title: 'Interview tip', text: 'If asked why a RAG bot answers from the wrong page, check ingestion first: shared menus and sidebars make every page look alike. Show a sample of the stored chunk text; it often explains the bug at once.' },
    plain: [
      { term: 'parser', means: 'A program that reads HTML into a tree of elements you can select and remove.', everyday: 'Taking a letter apart into address, body and signature.', ai: 'BeautifulSoup, lxml.' },
      { term: 'main content', means: 'The article itself, without the site template.', everyday: 'The story, not the newspaper’s masthead.', ai: 'trafilatura, readability.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Regex strip', value: '5/12 right' },
      { label: 'Parser, whole body', value: '7/12 right' },
      { label: 'Article only', value: '12/12 right', hot: true },
      { label: 'Size per page', value: '638 → 135 characters' },
    ],
    view: () => row(
      table({ title: 'top-1 page for 12 questions', cols: ['characters a page', 'right'],
        rows: [['638', '5/12'], ['555', '7/12'], ['135', '12/12']], lead: (i) => ['regex strip', 'parser, whole body', 'parser, article only'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_HTML, 'python', 'html_parse.py'), output(OUT_HTML, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i < 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'PDF',
    title: 'PDFs: drawing order, page furniture and scanned pages',
    kind: 'Step',
    body: [
      'A PDF does not store paragraphs. It stores <strong>pieces of text at positions</strong> on a page, in whatever order the program that made it drew them. Text extraction gives you that drawing order. We made a 3-page admin guide with ReportLab and read it back with pypdf to see the usual problems.',
      'Page 1 starts with a <strong>header</strong> and a <strong>page number</strong>, which repeat on every page, and words are <strong>broken by hyphens</strong> at line ends (“work-” / “spaces”). Page 2 has <strong>two columns</strong> drawn row by row, so plain extraction mixed them: “Owners manage billing. Every sign-in is logged.” Using each piece’s position (left column first, then right) restored the reading order.',
      'Page 3 is a <strong>scanned page</strong>: a picture of text. Its text layer holds only the header and footer, so the body is invisible to search. Detect pages with little or no text and send them to <strong>OCR</strong> (step 9), or to a layout model or a vision-language model (09 Vision-Language Models). Keep the page number of every chunk for citations.',
    ],
    example: { title: 'PDF checks', steps: [
      'Characters per page: near zero means scanned.',
      'Repeated first and last lines: headers, footers.',
      'Lines ending in “-”: broken words.',
      'Mixed sentences: columns read in the wrong order.',
    ] },
    note: { title: 'In AI', text: 'For hard PDFs (columns, tables, forms, scans), layout-aware parsers such as Docling, Unstructured, LlamaParse, Azure Document Intelligence or Amazon Textract return blocks with types and positions. They cost more and are slower than pypdf, so many pipelines try the cheap parser first and fall back per page.' },
    plain: [
      { term: 'text layer', means: 'The real characters stored in a PDF, separate from how the page looks.', everyday: 'Typed words, as opposed to a photo of a page.', ai: 'Empty on scanned pages.' },
      { term: 'reading order', means: 'The order a person reads the text, not the order it was drawn.', everyday: 'Finishing a newspaper column before the next.', ai: 'Needs positions or layout.' },
      { term: 'OCR', means: 'Optical character recognition: reading text out of a picture.', everyday: 'Typing up a photocopy.', ai: 'Tesseract, cloud OCR, VLMs.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Characters per page', value: '184, 195, 48' },
      { label: 'Page 1', value: 'header, page number, broken words' },
      { label: 'Page 2', value: 'columns mixed; fixed by position', hot: true },
      { label: 'Page 3', value: 'scanned: needs OCR' },
    ],
    view: () => row(
      table({ title: 'what pypdf returned', cols: ['characters', 'problem'],
        rows: [['184', 'header, footer, hyphens'], ['195', 'two columns mixed'], ['48', 'header and footer only']], lead: (i) => ['page 1', 'page 2', 'page 3'][i], rowTone: () => 'drop' }),
      col(codeBox(PY_PDF, 'python', 'pdf_extract.py'), output(OUT_PDF, { title: 'Output', tone: (i) => (i === 9 || i === 11 ? 'drop' : i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Clean',
    title: 'Cleaning: Unicode, broken words and page furniture',
    kind: 'Step',
    body: [
      'Extracted text is full of characters that look right but do not match a search. A PDF may store “fi” as one <strong>ligature</strong> character (ﬁ), a word processor adds <strong>no-break spaces</strong>, <strong>soft hyphens</strong> and invisible <strong>zero-width</strong> characters, and some text uses <strong>full-width digits</strong> (１００). To a computer “ﬁles” and “files” are different words.',
      'Our cleaner does five things: Unicode <strong>NFKC</strong> normalisation (turns ﬁ into fi and １００ into 100), removes soft hyphens and invisible characters, drops lines that appear on at least 60% of pages once digits are masked (the header and “Page # of #”), joins words split across lines (“work-” + “spaces”), and collapses whitespace. Search terms found went from <strong>0/7 to 7/7</strong>.',
      'Keep cleaning light and safe. Joining every line-end hyphen can turn “sign-” + “in” into “signin”, so we only join when the next line starts in lower case. Do not lower-case, remove stop words or stem the stored text: the LLM reads it, and the search index can do those things on its own copy.',
    ],
    example: { title: 'A safe cleaning order', steps: [
      'Unicode NFKC.',
      'Remove soft hyphens and invisible characters.',
      'Drop repeated headers and footers.',
      'Join broken words, then collapse whitespace.',
    ] },
    note: { title: 'Interview tip', text: 'Name NFKC and give one example (ligatures or full-width digits). It shows you have debugged real documents, not just tutorials. Mention that cleaning must be the same at query time for anything the search index normalises.' },
    plain: [
      { term: 'Unicode normalisation', means: 'Rewriting characters that look the same into one standard form.', everyday: 'Writing all dates the same way before sorting.', ai: 'unicodedata.normalize(NFKC).' },
      { term: 'ligature', means: 'Two letters printed as one character, like ﬁ.', everyday: 'Joined handwriting.', ai: 'Common in PDFs.' },
      { term: 'page furniture', means: 'Headers, footers and page numbers repeated on every page.', everyday: 'The chapter title at the top of each book page.', ai: 'Detect by repetition.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Furniture removed', value: 'header + “Page # of #”' },
      { label: 'ﬁles, ﬂat, １００', value: 'files, flat, 100' },
      { label: 'Terms found before', value: '0/7' },
      { label: 'Terms found after', value: '7/7', hot: true },
    ],
    view: () => row(
      table({ title: 'is the search term in the text?', cols: ['before', 'after'],
        rows: [['no', 'yes'], ['no', 'yes'], ['no', 'yes'], ['no', 'yes'], ['no', 'yes']], lead: (i) => ['workspace (hyphen)', 'files (ligature)', 'offline (ligature)', '100 (full-width)', 'remove (soft hyphen)'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_CLEAN, 'python', 'clean.py'), output(OUT_CLEAN, { title: 'Output', tone: (i) => (i === 10 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Tables',
    title: 'Tables: every chunk must say what its numbers mean',
    kind: 'Step',
    body: [
      'Tables break naive pipelines. PDF extraction gives you rows of loose cells, and when the table is split into chunks only the first chunk has the <strong>column names</strong>. A later chunk says “r08 Zurich 0.027 14”, and nobody, human or LLM, can tell the price from the number of backup days.',
      'We stored a 24-row table of regions three ways and asked 24 questions (“backup days in Tokyo”, “price per GB in Paris”), answering only from the retrieved chunk. <strong>Flat text</strong>: 1 of 4 chunks had column names, <strong>7/24</strong> answered. <strong>Markdown with the header repeated</strong> in every chunk: <strong>24/24</strong>. <strong>One sentence per row</strong> with the column names inside: <strong>24/24</strong>.',
      'The trade-off is size: row sentences cost 562 tokens against 232 for Markdown, but each chunk is small and precise. Use Markdown with repeated headers for medium tables, row sentences for lookups, and for big numeric tables (sums, filters, “which is cheapest?”) load them into SQL or a dataframe and let the model call a tool instead of RAG.',
    ],
    example: { title: 'Table options', steps: [
      'Flat cells: avoid.',
      'Markdown, header repeated per chunk.',
      'One sentence per row, with column names.',
      'Big numeric tables: SQL tool, not RAG.',
    ] },
    note: { title: 'In AI', text: 'Add a short summary of each table (what it lists, its columns, its date) as its own chunk too. Questions about the table as a whole (“which regions do you have?”) match the summary better than any single row.' },
    plain: [
      { term: 'header', means: 'The row of column names at the top of a table.', everyday: 'The labels on a spreadsheet’s first row.', ai: 'Repeat it in every chunk.' },
      { term: 'serialisation', means: 'Turning structured data into text.', everyday: 'Reading a table out loud over the phone.', ai: 'Markdown or sentences.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Flat text', value: '7/24 answered' },
      { label: 'Markdown, header repeated', value: '24/24, 232 tokens' },
      { label: 'Sentence per row', value: '24/24, 562 tokens', hot: true },
      { label: 'Lost header', value: '3 of 4 flat chunks' },
    ],
    view: () => row(
      table({ title: '24 lookups from the retrieved chunk', cols: ['chunks with header', 'tokens', 'answered'],
        rows: [['1 of 4', '132', '7/24'], ['3 of 3', '232', '24/24'], ['24 of 24', '562', '24/24']], lead: (i) => ['flat text', 'Markdown, header repeated', 'sentence per row'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_TABLES, 'python', 'tables.py'), output(OUT_TABLES, { title: 'Output', tone: (i) => (i === 0 || i === 3 ? 'drop' : i < 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Structure',
    title: 'Structure: pass the headings down to every chunk',
    kind: 'Step',
    body: [
      'A paragraph often means something only because of the heading above it. “You can ask within 30 days” is about refunds on yearly plans, but none of those words are in the sentence. Split it off on its own and search cannot find it for a refund question.',
      'So parse the structure (Markdown headings, HTML h1–h6, Word heading styles, PDF bookmarks or font sizes), track the <strong>heading path</strong> while you split, and put it in front of each chunk: “Billing &gt; Refunds &gt; Yearly plans: You can ask within 30 days.” On 10 questions over our billing guide, top-1 retrieval went from <strong>6/10</strong> with the paragraph alone to <strong>9/10</strong> with the path.',
      'Store the path as metadata as well. It gives the LLM context, makes citations readable (“see Billing &gt; Refunds”), and lets you filter to one section. 10 Chunking Strategies builds on this with chunk sizes, overlap and parent documents.',
    ],
    example: { title: 'Heading-aware splitting', steps: [
      'Read headings and their levels.',
      'Keep a stack: the path to the current section.',
      'Split along sections and paragraphs.',
      'Prefix each chunk with its path; store it too.',
    ] },
    note: { title: 'Interview tip', text: 'This is often called contextual chunk headers or contextual retrieval. A stronger version asks an LLM to write one sentence of context for each chunk from the whole document before embedding it; it costs a call per chunk but helps when headings are poor.' },
    plain: [
      { term: 'heading path', means: 'The chain of headings above a piece of text.', everyday: 'Book > Chapter > Section.', ai: 'Breadcrumb metadata.' },
      { term: 'structure-aware splitting', means: 'Splitting along the document’s own sections, not every N characters.', everyday: 'Cutting a cake along its layers.', ai: 'Markdown or HTML splitters.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Chunks', value: '9 paragraphs' },
      { label: 'Paragraph only', value: '6/10 right' },
      { label: 'Path + paragraph', value: '9/10 right', hot: true },
      { label: 'Example path', value: 'Billing > Refunds > Yearly plans' },
    ],
    view: () => row(
      table({ title: 'top-1 chunk for 10 questions', cols: ['right'],
        rows: [['6/10'], ['9/10']], lead: (i) => ['paragraph only', 'heading path + paragraph'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_STRUCTURE, 'python', 'headings.py'), output(OUT_STRUCTURE, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Metadata',
    title: 'Metadata: versions, permissions and filtering before ranking',
    kind: 'Step',
    body: [
      'Store <strong>metadata</strong> with every chunk: source and URL, title, heading path, page, dates, <strong>status or version</strong>, language, type, and the <strong>groups allowed to read it</strong>. Search uses it to filter; the LLM uses it to cite and to judge freshness.',
      '<strong>Versions</strong>: we added three refund policies from 2023, 2024 and 2026. The old ones use the word “refund” more, so plain search ranked both archived policies above the current one. Filtering on status fixed it, but <strong>where</strong> you filter matters: taking the top 3 and then removing archived chunks left only <strong>1 result</strong>; filtering <strong>before ranking</strong> gave the full 3.',
      '<strong>Permissions</strong>: a support agent asked about salary bands and plain search returned the HR page. With the agent’s groups in the filter it was gone. Copy access rights from the source system at ingestion time, filter inside the search query, and never rely on the prompt to hide a document the model has already seen.',
    ],
    example: { title: 'Useful chunk metadata', steps: [
      'source, url, title, section path, page.',
      'created, updated, version, status.',
      'allowed groups or users.',
      'language, document type, product.',
    ] },
    note: { title: 'In AI', text: 'Vector databases call this pre-filtering versus post-filtering. Most (pgvector, Qdrant, Weaviate, Pinecone) support filters inside the approximate search; with very selective filters some fall back to exact search, which is slower but correct. Section 13 compares them.' },
    plain: [
      { term: 'metadata filter', means: 'A rule on chunk fields applied during search, like status = current.', everyday: 'Only showing in-stock items on a shop.', ai: 'Pre-filter in the index.' },
      { term: 'access control (ACL)', means: 'Who is allowed to read a document.', everyday: 'Keys only some staff carry.', ai: 'Groups stored per chunk.' },
    ],
    lines: part(7),
    facts: [
      { label: 'No filter', value: 'two archived policies first' },
      { label: 'Filter after top 3', value: '1 result' },
      { label: 'Filter before ranking', value: '3 results, current first', hot: true },
      { label: 'Salary page, no check', value: 'leaked to support' },
    ],
    view: () => row(
      table({ title: 'yearly plan refund question', cols: ['results', 'first result'],
        rows: [['3', 'policy 2024 (archived)'], ['1', 'policy 2026'], ['3', 'policy 2026']], lead: (i) => ['no filter', 'filter after top 3', 'filter before ranking'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
      col(codeBox(PY_META, 'python', 'metadata_filter.py'), output(OUT_META, { title: 'Output', tone: (i) => (i === 2 || i === 4 ? 'keep' : i === 0 || i === 1 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Duplicates',
    title: 'Duplicates: exact hashes and MinHash for near-copies',
    kind: 'Step',
    body: [
      'Real document sets are full of copies: the same page under two URLs, a blog post that pastes a help article, an export in capitals, a copy with one line changed. They waste storage and, worse, <strong>fill the top results</strong> with the same text, so the LLM sees one fact four times and misses others.',
      '<strong>Exact copies</strong>: normalise the text (case, spacing, punctuation) and hash it with SHA-256; the same hash means the same text. <strong>Near copies</strong>: split each text into <strong>shingles</strong> (runs of 3 words) and compare sets with <strong>Jaccard</strong> similarity (shared ÷ total). <strong>MinHash</strong> estimates Jaccard from 64 small numbers per document, so it scales to millions (with LSH buckets to find candidate pairs). Our estimates were close: 0.86 against 0.81, 0.72 against 0.62.',
      'Of 12 documents, 8 were kept. Before dedup, the top 4 for a refunds question were 4 copies of one page; after, 4 different pages. One near-copy was <strong>kept on purpose</strong>: an old sync article that says the opposite of the current one (MinHash 0.56). Similar but contradictory documents are a version problem, so settle them with metadata (step 7), not similarity.',
    ],
    example: { title: 'Dedup in two passes', steps: [
      'Normalise text, then SHA-256: drop exact copies.',
      'Shingles + MinHash: find near copies.',
      'Merge above a threshold tuned on real pairs.',
      'Keep the other URLs as metadata.',
    ] },
    note: { title: 'Interview tip', text: 'Know the words shingle, Jaccard, MinHash and LSH, and say why MinHash works: the chance that two sets share the same minimum hash equals their Jaccard similarity. Then mention the threshold trade-off: too low merges different versions, too high keeps copies.' },
    plain: [
      { term: 'hash', means: 'A short fingerprint of text; the same text always gives the same hash.', everyday: 'A barcode for a document.', ai: 'SHA-256 for exact copies.' },
      { term: 'Jaccard similarity', means: 'Shared items divided by all items in two sets.', everyday: 'How much two shopping lists overlap.', ai: 'Near-duplicate score.' },
      { term: 'MinHash', means: 'A small signature that estimates Jaccard quickly.', everyday: 'Comparing two lists by a few random picks.', ai: 'Dedup at scale.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Exact copies', value: '2 (URL, capitals)' },
      { label: 'Near copies', value: '2 merged (0.86, 0.72)' },
      { label: 'Kept', value: '8 of 12', hot: true },
      { label: 'Top 4 for refunds', value: '4 copies → 4 pages' },
    ],
    view: () => row(
      table({ title: 'MinHash estimate against true Jaccard', cols: ['MinHash', 'true', 'decision'],
        rows: [['0.86', '0.81', 'merge'], ['0.72', '0.62', 'merge'], ['0.56', '0.57', 'keep (contradicts)']], lead: (i) => ['blog copy', 'edited copy', 'old sync page'][i], rowTone: (i) => (i === 2 ? 'hot' : 'keep') }),
      col(codeBox(PY_DEDUP, 'python', 'dedup.py'), output(OUT_DEDUP, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'OCR',
    title: 'Scanned pages: OCR mistakes and character n-grams',
    kind: 'Step',
    body: [
      'Scanned pages, photos and faxes go through <strong>OCR</strong>, and OCR makes mistakes: o becomes 0, l becomes 1, m becomes rn. One wrong letter makes a different word, so keyword search misses it and embeddings drift. We simulated this on 40 chunks and 22 questions, averaged over 20 random runs.',
      'With word search, top-1 accuracy fell from <strong>86.4%</strong> with clean text to <strong>73.9%</strong> when 20% of words had one misread letter, and 70.0% at 30%. Searching on <strong>character 3-grams</strong> (“ref”, “efu”, “fun”…) held at <strong>86.1%</strong> and 83.2%, because one wrong letter spoils only a few of a word’s 3-grams.',
      'Fixes, from cheapest: a better OCR setting (higher DPI, the right language), spell correction against your own vocabulary, character n-gram or fuzzy matching in the keyword index, and for hard pages a layout model or a vision-language model that reads the page image directly (09 Vision-Language Models). Keep the OCR confidence as metadata so you can find bad pages.',
    ],
    example: { title: 'Handling scans', steps: [
      'Detect pages with no text layer.',
      'OCR them; keep confidence per page.',
      'Index character n-grams or use fuzzy match.',
      'Send low-confidence pages to a VLM or a person.',
    ] },
    note: { title: 'In AI', text: 'Common choices: Tesseract (free, local), cloud OCR (Google Document AI, Azure, Amazon Textract), and OCR-free models that read the image (Donut, Nougat, or a hosted VLM). ColPali-style retrievers even embed page images directly, skipping text extraction.' },
    plain: [
      { term: 'character n-gram', means: 'A run of n letters inside a word.', everyday: 'Recognising a word from a few of its letters.', ai: 'Robust to typos.' },
      { term: 'OCR confidence', means: 'How sure the OCR engine is about each word or page.', everyday: 'A smudged word you are not sure you read right.', ai: 'Store as metadata.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Clean text', value: '86.4% both' },
      { label: '20% misread, words', value: '73.9%' },
      { label: '20% misread, 3-grams', value: '86.1%', hot: true },
      { label: '30% misread', value: '70.0% vs 83.2%' },
    ],
    view: () => row(
      table({ title: 'top-1 right, 22 questions × 20 runs', cols: ['words', '3-grams'],
        rows: [['86.4%', '86.4%'], ['82.7%', '86.6%'], ['80.5%', '86.6%'], ['73.9%', '86.1%'], ['70.0%', '83.2%']], lead: (i) => ['0% misread', '5%', '10%', '20%', '30%'][i], rowTone: (i) => (i >= 3 ? 'hot' : '') }),
      col(codeBox(PY_OCR, 'python', 'ocr_noise.py'), output(OUT_OCR, { title: 'Output', tone: (i) => (i >= 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Sync',
    title: 'Keeping the index in sync: hashes, upserts and deletes',
    kind: 'Step',
    body: [
      'Documents change: pages are edited, deleted and added every day. The index must follow, or the bot quotes a price that no longer exists. We simulated 1,000 documents (3–9 chunks each) for 30 days: each day 2% were edited, 0.5% deleted and 1% added.',
      '<strong>A: full rebuild every night</strong> is simple and always correct, but embedded <strong>189,532</strong> chunks. <strong>B: append only</strong> embedded just the new and changed chunks (8,177) but never deleted anything, so <strong>1,381 stale chunks</strong> (old versions and deleted pages) could still answer questions. <strong>C: hash sync</strong> gives each chunk a stable ID with a content hash, embeds only new hashes, and deletes IDs that are gone: <strong>8,177</strong> embeddings, <strong>0 stale</strong>, 23 times cheaper than A.',
      'Details that bite in practice: use the source system’s IDs and modified dates (or change events and webhooks) to find what to check; key chunks by content so inserting a paragraph does not shift every later chunk ID; re-embed everything when you change the embedding model (vectors from two models do not mix); and keep the content hash and ingestion date on every chunk.',
    ],
    example: { title: 'Hash-based sync', steps: [
      'Chunk ID = document ID + content hash.',
      'New hash: embed and upsert.',
      'Missing ID: delete it.',
      'New embedding model: rebuild everything.',
    ] },
    note: { title: 'Interview tip', text: 'Be ready for “how do you keep a RAG index fresh?”. Say: change detection, content hashes, upsert and delete, a full rebuild on model change, and a check that counts chunks per source against the source system.' },
    plain: [
      { term: 'upsert', means: 'Insert a record, or update it if its ID already exists.', everyday: 'Replacing a contact card instead of adding a second one.', ai: 'Vector DB write.' },
      { term: 'stale chunk', means: 'A chunk whose source changed or was deleted.', everyday: 'An old menu still on the table.', ai: 'Causes outdated answers.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Full nightly rebuild', value: '189,532 embedded' },
      { label: 'Append only', value: '1,381 stale chunks' },
      { label: 'Hash sync', value: '8,177 embedded, 0 stale', hot: true },
      { label: 'Saving vs rebuild', value: '23×' },
    ],
    view: () => row(
      col(
        table({ title: '30 days, 1,000 documents', cols: ['embedded', 'stale'],
          rows: [['189,532', '0'], ['8,177', '1,381'], ['8,177', '0']], lead: (i) => ['A full rebuild nightly', 'B append only', 'C hash sync'][i], rowTone: (i) => (i === 2 ? 'keep' : 'drop') }),
        callout('Ingestion decides what RAG can find: parse the real content, clean it, keep tables and headings meaningful, store metadata for versions and permissions, remove copies, and keep the index in sync with content hashes.', 'hot'),
      ),
      col(codeBox(PY_SYNC, 'python', 'sync.py'), output(OUT_SYNC, { title: 'Output', tone: (i) => (i === 3 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about document processing',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 3, 5 and 7 come up most: why ingestion matters, PDF problems, tables, and metadata filters (pre versus post). Be ready to sketch the pipeline and to say how you would keep the index fresh.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, connect it to real sources: which parser for HTML, PDF, Word and scans, how you keep tables and headings meaningful, how permissions are copied from the source system, and how you sync changes without rebuilding everything.' },
    view: () => row(col(...DOC_QA.slice(0, 5)), col(...DOC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is boilerplate cost; 2 is page furniture; 3 is Jaccard; 4 is re-index maths; 5 is rows to sentences.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build an ingestion script for your own documents: 10 web pages, 5 PDFs (one scanned) and one spreadsheet. Store chunks with source, page, heading path, updated date, access group and content hash. Write 20 questions with the right source, measure top-1 retrieval before and after each cleaning step, then edit two files, delete one, and show your sync embeds only what changed.' },
    lines: part(11),
    view: () => row(
      col(...DOC_PRACTICE_CARDS),
      col(
        codeBox(DOC_PY_PRACTICE, 'python', 'practice.py'),
        output(DOC_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
