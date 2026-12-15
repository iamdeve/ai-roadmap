// 04 · Data Collection: where data comes from, CSV, JSON, an API page by
// page, rate limits and a cache, scraping HTML, logs as labels, human labels
// and agreement, sampling bias, robots.txt / licences / privacy, and a raw
// folder with a manifest: one small review dataset collected end to end.
//
// Every output below is real: a tiny test site (FastAPI 0.118 + uvicorn 0.25)
// ran on 127.0.0.1:8770 with a paginated review API (3 calls per second),
// a forum page and robots.txt. Python 3.11 with requests 2.31, BeautifulSoup
// 4.12, pandas 2.0, NumPy 1.25 and scikit-learn 1.3 collected from it.
// No internet was used. The Interview and Practice steps were added later; their
// exercises ran offline on Python 3.13 with pandas 3.1 and scikit-learn 1.10.

import { esc } from '../../engine/measure';
import { span } from '../lines';
import type { Lesson } from '../types';
import { callout, cells, code as codeBox, col, graph, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- code panel, files, snippets and real outputs
const CODE = String.raw`# collect.py: build a small review dataset from 5 sources
import csv, hashlib, json, re, shutil, time
from datetime import date
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.robotparser import RobotFileParser

# 1 sources: every example remembers where it came from
SITE = "http://127.0.0.1:8770"
RAW = Path("data/raw") / date.today().isoformat()
RAW.mkdir(parents=True, exist_ok=True)
rows = []                      # one dict per review

def add(source, id, text, stars):
    rows.append({"source": source, "id": str(id),
                 "text": text, "stars": int(stars)})

# 2 CSV: a shop database export
shutil.copy("shop_export.csv", RAW)
with open(RAW / "shop_export.csv", newline="") as f:
    for r in csv.DictReader(f):
        add("shop", r["id"], r["text"], r["stars"])

# 3 JSON: the mobile app export (nested)
shutil.copy("app_reviews.json", RAW)
data = json.load(open(RAW / "app_reviews.json"))
for r in data["reviews"]:
    add("app", r["id"], r["text"], r["rating"])

# 4 + 5 API: page by page, at a polite pace, saved raw
(RAW / "api").mkdir(exist_ok=True)
page = 1
while page is not None:
    path = RAW / "api" / f"page_{page:03}.json"
    if not path.exists():           # saved before? no call
        r = requests.get(f"{SITE}/reviews", timeout=10,
                         params={"page": page, "per_page": 4})
        r.raise_for_status()
        path.write_text(r.text)
        time.sleep(0.35)            # limit: 3 per second
    body = json.loads(path.read_text())
    for r in body["items"]:
        add("api", r["id"], r["text"], r["stars"])
    page = body["next_page"]

# 6 HTML: a forum page, only if robots.txt allows it
robots = RobotFileParser(f"{SITE}/robots.txt")
robots.read()
if robots.can_fetch("my-bot", f"{SITE}/forum"):
    html = requests.get(f"{SITE}/forum", timeout=10).text
    (RAW / "forum.html").write_text(html)
    soup = BeautifulSoup(html, "html.parser")
    for div in soup.select("div.review"):   # skips ads
        text = div.select_one("p.text").get_text(strip=True)
        stars = div.select_one("span.stars").get_text()
        stars = stars.count("★")
        add("forum", div["data-id"], text, stars)

# 7 logs: thumbs up / down become labels for answers
shutil.copy("app.log", RAW)
LINE = re.compile(r"answer=(\w+) event=(thumbs_up|thumbs_down)")
feedback = [{"answer": m[1], "label": int(m[2] == "thumbs_up")}
            for m in map(LINE.search, open(RAW / "app.log")) if m]

# 8 labels: a first label from the stars
def star_label(s):
    return "pos" if s >= 4 else "neg" if s <= 2 else "neu"
df = pd.DataFrame(rows)
df["label"] = df["stars"].map(star_label)

# 9 sampling: a random 6 go to people to check
check = df.sample(6, random_state=0)
check.to_csv("data/to_check.csv", index=False)

# 10 privacy: mask emails and phone numbers in text
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?\d[\d -]{7,}\d")
df["text"] = df["text"].str.replace(EMAIL, "[EMAIL]", regex=True)
df["text"] = df["text"].str.replace(PHONE, "[PHONE]", regex=True)

# 11 store: dataset + a manifest that says what is in raw/
df.to_json("data/reviews.jsonl", orient="records", lines=True)
def sha(p):                       # a fingerprint of the file
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]
files = {str(p.relative_to(RAW)): sha(p)
         for p in sorted(RAW.rglob("*"))
         if p.is_file() and p.name != "manifest.json"}
by_source = df["source"].value_counts().to_dict()
manifest = {"collected": RAW.name, "rows": len(df),
            "by_source": by_source, "files": files}
json.dump(manifest, open(RAW / "manifest.json", "w"), indent=2)

print("rows:", len(df), by_source)
for name, h in files.items():
    print(h, name)
print(df["label"].value_counts().to_dict())
print("feedback labels:", len(feedback))

# 12 practice: five small offline exercises
import csv, hashlib, io, re
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# P1 a comma inside quotes
line = '7,Laptop,"light, quiet, fast",5'
print("P1", len(line.split(",")), len(next(csv.reader(io.StringIO(line)))))

# P2 flatten nested JSON
reviews = [{"id": 1, "user": {"name": "Ana", "country": "PK"}, "stars": 5},
           {"id": 2, "user": {"name": "Bo", "country": "DE"}, "stars": 2}]
flat = pd.json_normalize(reviews)
print("P2", list(flat.columns))

# P3 parse log lines into rows
log = """10:02 INFO user=17 event=rated stars=4
10:03 DEBUG cache hit
10:05 INFO user=9 event=rated stars=1"""
pat = re.compile(r"user=(\d+) event=rated stars=(\d)")
rows = [dict(user=int(u), stars=int(s)) for u, s in pat.findall(log)]
print("P3", rows)

# P4 how much do two labellers agree?
a = ["pos", "neg", "pos", "pos", "neg", "neu", "pos", "neg"]
b = ["pos", "neg", "neg", "pos", "neg", "pos", "pos", "neg"]
agree = sum(x == y for x, y in zip(a, b)) / len(a)
print("P4", agree, round(cohen_kappa_score(a, b), 2))

# P5 a fingerprint changes with one character
h1 = hashlib.sha256(b"id,text\n1,love it\n").hexdigest()[:12]
h2 = hashlib.sha256(b"id,text\n1,love it!\n").hexdigest()[:12]
print("P5", h1, h2, h1 == h2)`;

const FILE_CSV = String.raw`id,product,text,stars,date
1,Phone,"love it, fast",5,2026-11-02
2,Laptop,too slow,2,2026-11-03
3,Phone,good value,4,2026-11-05
4,Laptop,broke after a week,1,2026-11-06
5,Phone,it is ok,3,2026-11-08`;

const FILE_JSON = String.raw`{
  "exported": "2026-12-01",
  "reviews": [
    {"id": "a1", "rating": 5, "text": "great camera",
     "user": {"name": "Sara", "country": "PK"},
     "tags": ["camera"]},
    {"id": "a2", "rating": 2, "text": "battery dies fast",
     "user": {"name": "Ben", "country": "UK"},
     "tags": ["battery", "bug"]},
    {"id": "a3", "rating": 4, "text": "nice screen",
     "user": {"name": "Ali", "country": "PK"},
     "tags": []}
  ]
}`;

const FILE_HTML = String.raw`<html><body>
<h1>Phone forum</h1>
<div class="review" data-id="f1">
  <p class="text">Camera is amazing at night</p>
  <span class="stars">★★★★★</span>
</div>
<div class="review" data-id="f2">
  <p class="text">Gets hot when gaming</p>
  <span class="stars">★★☆☆☆</span>
</div>
<div class="ad">
  <p class="text">BUY CHEAP PHONES!!!</p>
</div>
<div class="review" data-id="f3">
  <p class="text">Fine, nothing special</p>
  <span class="stars">★★★☆☆</span>
</div>
</body></html>`;

const FILE_LOG = String.raw`10:02:11 INFO  user=17 answer=q1 event=shown
10:02:19 INFO  user=17 answer=q1 event=thumbs_up
10:05:40 INFO  user=23 answer=q2 event=shown
10:05:52 INFO  user=23 answer=q2 event=thumbs_down
10:06:03 ERROR model timeout after 30s
10:07:30 INFO  user=31 answer=q3 event=shown
10:07:31 INFO  user=31 answer=q3 event=copied
10:09:12 INFO  user=17 answer=q4 event=thumbs_up`;

const PY_CSV = String.raw`import csv
import pandas as pd

line = open("shop_export.csv").readlines()[1]
print(line.strip().split(","))     # naive split

with open("shop_export.csv", newline="") as f:
    rows = list(csv.DictReader(f))
print(len(rows), "rows")
print(rows[0])

df = pd.read_csv("shop_export.csv")
print(df["stars"].dtype, df["stars"].mean())`;

const PY_JSON = String.raw`import json
import pandas as pd

with open("app_reviews.json") as f:
    data = json.load(f)
print(type(data), len(data["reviews"]))
print(data["reviews"][1]["user"]["country"])

df = pd.json_normalize(data["reviews"])
print(df[["id", "rating", "text", "user.country"]])`;

const PY_PAGES = String.raw`import requests

URL = "http://127.0.0.1:8770/reviews"
items, page = [], 1
while page is not None:                # None: no more pages
    r = requests.get(URL, timeout=10,
                     params={"page": page, "per_page": 4})
    r.raise_for_status()
    data = r.json()
    items += data["items"]
    print("page", page, "->", len(data["items"]), "items,",
          "next_page =", data["next_page"])
    page = data["next_page"]
print(len(items), "of", data["total"], "reviews")`;

const PY_PACE = String.raw`import time, requests

URL = "http://127.0.0.1:8770/reviews"  # 3 calls / second

def fetch_all(pause):
    t0 = time.monotonic()
    for page in range(1, 6):           # 5 pages of 2
        r = requests.get(URL, timeout=10,
                params={"page": page, "per_page": 2})
        t = time.monotonic() - t0
        print(f"  page {page}  t={t:.2f} s  {r.status_code}")
        time.sleep(pause)

print("pause 0");    fetch_all(0)
time.sleep(1.1)                        # let the window clear
print("pause 0.35"); fetch_all(0.35)`;

const PY_SCRAPE = String.raw`import requests
from bs4 import BeautifulSoup

URL = "http://127.0.0.1:8770/forum"
html = requests.get(URL, timeout=10).text
soup = BeautifulSoup(html, "html.parser")
for div in soup.select("div.review"):       # skips the ad
    text = div.select_one("p.text").get_text(strip=True)
    stars = div.select_one("span.stars").get_text()
    print(div["data-id"], stars.count("★"), text)`;

const PY_LOGS = String.raw`import re

LINE = re.compile(r"answer=(\w+) event=(thumbs_\w+)")
rows = []
for line in open("app.log"):
    m = LINE.search(line)
    if m:                          # feedback lines only
        label = int(m[2] == "thumbs_up")
        rows.append({"answer": m[1], "label": label})
for r in rows:
    print(r)
print("kept", len(rows), "of 8 lines")`;

const PY_LABELS = String.raw`from sklearn.metrics import cohen_kappa_score

a = "pos neg pos neg pos neg neu pos neg pos".split()   # person A
b = "pos neg neu neg pos neg pos pos neg pos".split()   # person B
same = sum(x == y for x, y in zip(a, b))
print("agree:", same, "of", len(a), "=", same / len(a))
print("kappa:", round(cohen_kappa_score(a, b), 2))`;

const PY_SAMPLE = String.raw`import numpy as np, pandas as pd

rng = np.random.default_rng(0)
# 200 reviews, newest first; the newest 50 came after a bad update
neg = np.r_[rng.random(50) < 0.7, rng.random(150) < 0.2]
df = pd.DataFrame({"label": np.where(neg, "neg", "pos")})
def share(d):
    n = (d.label == "neg").sum()
    return f"{n:>2} of {len(d)} neg = {n / len(d):.0%}"

print("all       ", share(df))
print("first 40  ", share(df.head(40)))
print("random 40 ", share(df.sample(40, random_state=1)))
strat = df.groupby("label").sample(frac=0.2, random_state=1)
print("stratified", share(strat))`;

const PY_PRIV = String.raw`import hashlib, re
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?\d[\d -]{7,}\d")
def mask(t):
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", t))
def pseudo(name, salt="keep-this-secret"):
    h = hashlib.sha256((salt + name).encode()).hexdigest()
    return "u_" + h[:8]
print(mask("mail sara.k@example.com or call 0301 555 1234"))
print(mask("Screen 6.1 inch, 128 GB"))
print(pseudo("Sara"), pseudo("Sara"), pseudo("Ben"))`;

const OUT_CSV = String.raw`['1', 'Phone', '"love it', ' fast"', '5', '2026-11-02']
5 rows
{'id': '1', 'product': 'Phone', 'text': 'love it, fast', 'stars': '5', 'date': '2026-11-02'}
int64 3.0`;

const OUT_JSON = String.raw`<class 'dict'> 3
UK
   id  rating               text user.country
0  a1       5       great camera           PK
1  a2       2  battery dies fast           UK
2  a3       4        nice screen           PK`;

const OUT_PAGES = String.raw`page 1 -> 4 items, next_page = 2
page 2 -> 4 items, next_page = 3
page 3 -> 2 items, next_page = None
10 of 10 reviews`;

const OUT_PACE = String.raw`pause 0
  page 1  t=0.01 s  200
  page 2  t=0.01 s  200
  page 3  t=0.02 s  200
  page 4  t=0.02 s  429
  page 5  t=0.02 s  429
pause 0.35
  page 1  t=0.01 s  200
  page 2  t=0.36 s  200
  page 3  t=0.72 s  200
  page 4  t=1.08 s  200
  page 5  t=1.44 s  200`;

const OUT_CACHE = String.raw`run 1: network network network
run 2: cache cache cache
page_001.json page_002.json page_003.json`;

const OUT_SCRAPE = String.raw`f1 5 Camera is amazing at night
f2 2 Gets hot when gaming
f3 3 Fine, nothing special`;

const OUT_LOGS = String.raw`{'answer': 'q1', 'label': 1}
{'answer': 'q2', 'label': 0}
{'answer': 'q4', 'label': 1}
kept 3 of 8 lines`;

const OUT_LABELS = String.raw`agree: 8 of 10 = 0.8
kappa: 0.66`;

const OUT_SAMPLE = String.raw`all        63 of 200 neg = 32%
first 40   27 of 40 neg = 68%
random 40  14 of 40 neg = 35%
stratified 13 of 40 neg = 32%`;

const OUT_ROBOTS = String.raw`/forum True
/private/users False`;

const OUT_PRIV = String.raw`mail [EMAIL] or call [PHONE]
Screen 6.1 inch, 128 GB
u_352d1c38 u_352d1c38 u_d05c9035`;

const OUT_COLLECT = String.raw`rows: 21 {'api': 10, 'shop': 5, 'app': 3, 'forum': 3}
145860ba0a7c api/page_001.json
050ef6ad2e2a api/page_002.json
955d80d063b3 api/page_003.json
52c856952b4b app.log
3cdda5b461ba app_reviews.json
2901868018db forum.html
d7cc6fc681e8 shop_export.csv
{'pos': 10, 'neg': 8, 'neu': 3}
feedback labels: 3`;

const OUT_JSONL = String.raw`{"source":"shop","id":"1","text":"love it, fast","stars":5,"label":"pos"}
{"source":"shop","id":"2","text":"too slow","stars":2,"label":"neg"}`;

const TREE = `data/
├── raw/
│   └── 2026-12-10/
│       ├── api/
│       │   ├── page_001.json
│       │   ├── page_002.json
│       │   └── page_003.json
│       ├── app.log
│       ├── app_reviews.json
│       ├── forum.html
│       ├── manifest.json
│       └── shop_export.csv
├── reviews.jsonl
└── to_check.csv`;

// ---------------------------------------------------------------- data for the diagrams
/** The 10 reviews the test API serves (r1 … r10). */
const apiTexts = ['fast delivery', 'screen cracked', 'works fine', 'too expensive', 'best buy this year',
  'stopped charging', 'ok for the price', 'love the colour', 'speaker is weak', 'would buy again'];
const annA = 'pos neg pos neg pos neg neu pos neg pos'.split(' ');
const annB = 'pos neg neu neg pos neg pos pos neg pos'.split(' ');
/** 1 = negative, for the 200 reviews of the sampling step (newest first), as NumPy made them. */
const NEG = '11110010100101010111111111001111101110011111101110000101000101100010010000000000000000001000100010000000000010010100010100000000100000000000000100100010100001010000000000000100000000100100001001001000';

const labelTone = (l: string): Tone => (l === 'pos' ? 'keep' : l === 'neg' ? 'b' : 'a');

/** A small grid of squares (12 px), for 200 items; same classes as views.dots(). */
function miniDots(s: { title: string; sub?: string; bits: string; cols: number; caption?: string }): string {
  const ds = [...s.bits].map((b, i) => `<i class="dot${b === '1' ? ' t-null' : ''}" style="--i:${i};width:12px;height:12px;border-radius:3px;border-width:1px"></i>`).join('');
  return `<figure class="cells dots">
    <figcaption><b>${esc(s.title)}</b>${s.sub ? `<span>${esc(s.sub)}</span>` : ''}</figcaption>
    <div class="dots-grid" style="--c:${s.cols};grid-template-columns:repeat(${s.cols},12px);gap:3px">${ds}</div>
    ${s.caption ? `<p class="cap">${s.caption}</p>` : ''}
  </figure>`;
}

const sourcesGraph = () => graph({
  w: 440, h: 292,
  nodes: [
    { id: 'csv', x: 88, y: 26, box: 168, label: 'shop export · CSV', tone: 'keep' },
    { id: 'json', x: 88, y: 74, box: 168, label: 'app export · JSON', tone: 'keep' },
    { id: 'api', x: 88, y: 122, box: 168, label: 'review API', tone: 'keep' },
    { id: 'web', x: 88, y: 170, box: 168, label: 'forum page · HTML', tone: 'keep' },
    { id: 'log', x: 88, y: 218, box: 168, label: 'app.log', tone: 'keep' },
    { id: 'ppl', x: 88, y: 266, box: 168, label: 'people · labels', tone: 'a' },
    { id: 'raw', x: 350, y: 122, box: 172, label: 'data/raw/', sub: 'saved as it came', tone: 'hot' },
  ],
  edges: [
    { from: 'csv', to: 'raw', dir: true }, { from: 'json', to: 'raw', dir: true }, { from: 'api', to: 'raw', dir: true },
    { from: 'web', to: 'raw', dir: true }, { from: 'log', to: 'raw', dir: true }, { from: 'ppl', to: 'raw', dir: true, dash: true, tone: 'a' },
  ],
});

const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const DC_QA = [
  card('1. Where does training data come from?', 'Your own databases and exports, partner or public APIs, scraped pages, app logs (what users did), and people labelling examples. Each example should keep its source and id, so you can trace and fix it later (step 1).'),
  card('2. CSV, JSON, JSONL or Parquet?', 'CSV for flat tables people open in a spreadsheet; JSON for nested records; JSONL (one JSON object per line) for large text datasets you stream; Parquet, a compressed column format, for big tables you filter and aggregate (steps 2, 3 and 11).'),
  card('3. How do you collect from a paginated API?', 'Follow the page number or cursor until there is none, stay under the rate limit with a pause, retry 429 and 5xx with backoff, and cache each page on disk so a rerun does not fetch it again (steps 4 and 5).'),
  card('4. Is it fine to scrape a site?', 'Check robots.txt, the terms of use and the content licence first, go slowly, and collect no personal data you do not need. Prefer an official API or dataset when one exists. Legal rules differ by country, so ask when unsure (steps 6 and 10).'),
  card('5. Explicit vs implicit labels?', 'Explicit labels come from people judging examples (stars, a tag); implicit labels come from behaviour in logs (clicked, returned, skipped). Implicit labels are cheap and plentiful but noisy and biased by what the app showed (steps 7 and 8).'),
  card('6. How do you know your labels are good?', 'Have two people label the same sample and measure agreement. Cohen’s kappa corrects for agreement by chance: 0.75 raw agreement gave kappa 0.56 in practice 4. Low agreement means the guidelines are unclear, not that people are careless (step 8).'),
  card('7. What is sampling bias? Give an example.', 'The data you collected differs from the data the model will see: only reviews from one app version, only users who chose to answer, only daytime traffic. Compare the class and feature mix of your sample with the real population (step 9).'),
  card('8. How do you handle personal data?', 'Collect only what the task needs, mask or remove emails, phones and names, replace ids with a salted hash, store it securely, and follow the privacy law that applies, such as GDPR. Never put raw personal data into a prompt or a public dataset (step 10).'),
  card('9. Why keep raw data untouched?', 'So any cleaning bug can be fixed by rerunning from raw, and so you can say exactly which data trained a model. A manifest with row counts and a SHA-256 per file shows if anything changed (step 11, practice 5).'),
  card('10. You have very few labels. What can you do?', 'Start with a small, carefully labelled set and a simple baseline; label the examples the model is least sure about first (active learning); use weak labels from rules or logs; or use a pretrained model and fine-tune on few examples (steps 7 and 8).'),
];

const DC_PRACTICE_CARDS = [
  card('1. A comma inside quotes', 'Split the line 7,Laptop,"light, quiet, fast",5 with str.split(",") and with the csv module. How many fields does each give?'),
  card('2. Nested JSON', 'Flatten two reviews that each hold a nested user object into one table with pd.json_normalize. What are the column names?'),
  card('3. Logs to rows', 'Use one regular expression to turn the INFO rated lines of a short log into dicts of user and stars, skipping the DEBUG line.'),
  card('4. Agreement', 'Two people labelled the same 8 reviews. Compute raw agreement and Cohen’s kappa.'),
  card('5. Fingerprint', 'Hash two small CSV texts that differ by one “!” with SHA-256 and compare the first 12 hex characters.'),
  card('6. Say it out loud', 'Explain to a product manager why “we have a million log events” does not mean “we have a million good labels”.', 'keep'),
];

const DC_PY_PRACTICE = String.raw`import csv, hashlib, io, re
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# P1 a comma inside quotes
line = '7,Laptop,"light, quiet, fast",5'
print("P1", len(line.split(",")), len(next(csv.reader(io.StringIO(line)))))

# P2 flatten nested JSON
reviews = [{"id": 1, "user": {"name": "Ana", "country": "PK"}, "stars": 5},
           {"id": 2, "user": {"name": "Bo", "country": "DE"}, "stars": 2}]
flat = pd.json_normalize(reviews)
print("P2", list(flat.columns))

# P3 parse log lines into rows
log = """10:02 INFO user=17 event=rated stars=4
10:03 DEBUG cache hit
10:05 INFO user=9 event=rated stars=1"""
pat = re.compile(r"user=(\d+) event=rated stars=(\d)")
rows = [dict(user=int(u), stars=int(s)) for u, s in pat.findall(log)]
print("P3", rows)

# P4 how much do two labellers agree?
a = ["pos", "neg", "pos", "pos", "neg", "neu", "pos", "neg"]
b = ["pos", "neg", "neg", "pos", "neg", "pos", "pos", "neg"]
agree = sum(x == y for x, y in zip(a, b)) / len(a)
print("P4", agree, round(cohen_kappa_score(a, b), 2))

# P5 a fingerprint changes with one character
h1 = hashlib.sha256(b"id,text\n1,love it\n").hexdigest()[:12]
h2 = hashlib.sha256(b"id,text\n1,love it!\n").hexdigest()[:12]
print("P5", h1, h2, h1 == h2)`;
const DC_OUT_PRACTICE = String.raw`P1 6 4
P2 ['id', 'stars', 'user.name', 'user.country']
P3 [{'user': 17, 'stars': 4}, {'user': 9, 'stars': 1}]
P4 0.75 0.56
P5 206cb1da268a 8e1bc7cedf8b False`;

// ---------------------------------------------------------------- lesson
export const lesson: Lesson = {
  id: '04-data-collection',
  code: CODE,
  factsTitle: 'The dataset',
  factsFoot: 'Every output here is real: a tiny test site ran on this computer (127.0.0.1:8770) and Python collected from it. No internet was used.',
  steps: [
  {
    label: 'Sources',
    title: 'Data collection: where examples come from',
    kind: 'Concept',
    body: [
      'A model learns from <strong>examples</strong>. Say you want a model that reads a product review and says if the writer is happy. One example is one review text plus its <strong>label</strong>: the right answer (<code>pos</code>, <code>neg</code> or <code>neu</code> for neutral). <strong>Data collection</strong> is gathering those examples from wherever they live and saving them, unchanged, in one place.',
      'Data lives in a few kinds of places: <strong>files</strong> someone exported (CSV, JSON), <strong>databases</strong>, <strong>APIs</strong> (another program that answers requests), <strong>web pages</strong>, <strong>logs</strong> that apps write while they run, <strong>sensors</strong> (camera, microphone, GPS) and <strong>people</strong> who add labels by hand.',
      'In this lesson you build one small review dataset from five of them. All of it runs on your own computer: a tiny test website at <code>127.0.0.1:8770</code> plays the review API and the forum.',
    ],
    example: { title: 'What we will collect', steps: [
      'Shop export (CSV): 5 reviews. App export (JSON): 3 reviews.',
      'Review API: 10 reviews, in 3 pages. Forum page (HTML): 3 reviews.',
      '5 + 3 + 10 + 3 = <strong>21 reviews</strong>, each tagged with where it came from.',
      'Plus the app log: 3 thumbs up / down clicks, which become labels for a chatbot.',
    ] },
    note: { title: 'In AI', text: 'Most of the work in a real AI project is the data, not the model. A model can only be as good as the examples it learned from.' },
    plain: [
      { term: 'example / dataset', means: 'An example is one item the model learns from; a dataset is the whole collection of them.', everyday: 'One flash card, and the whole box of flash cards.', ai: 'A review classifier might learn from 50,000 reviews: 50,000 examples.' },
      { term: 'label', means: 'The right answer stored with an example, which the model learns to predict.', everyday: 'The answer written on the back of a flash card.', ai: 'pos / neg for a review, “cat” for a photo, a thumbs up for a chatbot answer.' },
      { term: 'source', means: 'The place a piece of data came from: a file, a database, an API, a web page, a log, a person.', everyday: 'The shop you bought each item from, written on the receipt.', ai: 'Keeping the source per row lets you drop or fix one bad source later.' },
      { term: '127.0.0.1 (localhost)', means: 'The address of your own computer; a server there is reached without the internet.', everyday: 'Calling your own phone number from your own house line.', ai: 'Test servers and local models run here while you build.' },
    ],
    lines: span(CODE, '# 1 sources', '"text": text, "stars"'),
    facts: [
      { label: 'Sources', value: '5', hint: '+ people' },
      { label: 'Reviews', value: '21', hot: true },
      { label: 'Chatbot labels', value: '3', hint: 'from the log' },
      { label: 'Network', value: 'localhost only' },
    ],
    view: () => row(
      sourcesGraph(),
      table({ title: 'where data comes from', cols: ['source', 'example', 'Python reads it with'], wave: true,
        rows: [['file: CSV / JSON', 'shop export', 'csv, json, pandas'], ['database', 'orders table', 'sqlite3, SQL'],
          ['API', 'review service', 'requests'], ['web page', 'forum', 'requests + bs4'], ['log', 'app.log', 're (regex)'],
          ['sensor', 'camera, GPS', 'the device’s library'], ['people', 'labelling sheet', 'a CSV of labels']],
        rowTone: (i) => (i === 1 || i === 5 ? '' : i === 6 ? 'a' : 'keep'),
        caption: 'Green: used in this lesson. Amber: people add labels (step 8). Databases have their own SQL lesson.' }),
    ),
  },
  {
    label: 'CSV',
    title: 'CSV: a table saved as plain text',
    kind: 'Step',
    body: [
      '<strong>CSV</strong> (comma-separated values) is a table saved as text: one line per row, commas between the values, and a first line, the <strong>header</strong>, with the column names. A value that contains a comma is wrapped in double quotes: <code>"love it, fast"</code>.',
      'So never split a line on commas yourself: the first line of output shows the naive <code>split(",")</code> cutting row 1 into 6 pieces instead of 5. Python’s <code>csv</code> module understands the quotes. <code>csv.DictReader</code> gives one dict per row, with the header names as keys, and <strong>every value as text</strong>: stars is <code>\'5\'</code>, not <code>5</code>.',
      '<code>pd.read_csv</code> also handles the quotes, and it guesses a type for each column: stars becomes whole numbers (<code>int64</code>), so the mean works straight away.',
    ],
    example: { steps: [
      'Row 1 as text: <code>1,Phone,"love it, fast",5,2026-11-02</code>.',
      '<code>split(",")</code> → 6 parts: <code>\'"love it\'</code> and <code>\' fast"\'</code> are one value broken in two.',
      'DictReader → <code>text: \'love it, fast\'</code>, <code>stars: \'5\'</code> (a string).',
      'read_csv → stars are numbers: (5 + 2 + 4 + 1 + 3) / 5 = 15 / 5 = <strong>3.0</strong>.',
    ] },
    note: { title: 'Watch out', text: 'CSV files differ: some use ; between values (common in European exports) or another text encoding. If the columns or letters look wrong, pass sep=";" or encoding="latin-1" to read_csv.' },
    plain: [
      { term: 'CSV', means: 'Comma-separated values: a table as plain text, one line per row, commas between values.', everyday: 'A shopping list where each line is “item, amount, price”.', ai: 'The most common way tables of examples and labels are passed around.' },
      { term: 'header', means: 'The first line of a CSV, which names the columns.', everyday: 'The top row of a register: name, class, mark.', ai: 'Header names become the column names your code uses, like text and label.' },
      { term: 'quoting ("…")', means: 'Double quotes around a value mean “the commas inside are part of the text”.', everyday: 'Writing “Smith, John” in quotes so it is one name, not two.', ai: 'Review and chat texts are full of commas, so quoting matters.' },
      { term: 'int64 (dtype)', means: 'The type pandas gave a column: int64 is whole numbers stored in 64 bits.', everyday: 'A column marked “numbers only” so you can add it up.', ai: 'Labels and counts must be numbers, not text, before a model can use them.' },
    ],
    lines: span(CODE, '# 2 CSV', 'add("shop"'),
    facts: [
      { label: 'Rows', value: '5' },
      { label: 'Naive split', value: '6 parts', hint: 'wrong' },
      { label: 'DictReader stars', value: "'5'", hint: 'text' },
      { label: 'read_csv mean', value: '3.0', hot: true },
    ],
    view: () => col(
      row(
        output(FILE_CSV, { title: 'shop_export.csv · the file as text', tone: (i) => (i === 0 ? 'b' : i === 1 ? 'hot' : '') }),
        codeBox(PY_CSV, 'python', 'read_csv.py'),
      ),
      output(OUT_CSV, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 3 ? 'keep' : '') }),
    ),
  },
  {
    label: 'JSON',
    title: 'JSON: nested data from an app',
    kind: 'Step',
    body: [
      '<strong>JSON</strong> stores data as text with two shapes: <code>{ }</code> objects of <code>"key": value</code> pairs, and <code>[ ]</code> lists. They can sit inside each other: this app export is an object, holding a list of reviews, each holding a <code>user</code> object. That is <strong>nested</strong> data.',
      '<code>json.load</code> turns the file into Python dicts and lists. You reach inside with keys and indexes, one level at a time: <code>data["reviews"][1]["user"]["country"]</code> is <code>\'UK\'</code>.',
      'Models want flat tables. <code>pd.json_normalize</code> flattens the nesting: <code>user</code> becomes the columns <code>user.name</code> and <code>user.country</code>. For big datasets, <strong>JSON Lines</strong> (<code>.jsonl</code>) is common: one JSON object per line, so you can add or read one example at a time. The final dataset in step 11 is saved that way.',
    ],
    example: { title: 'Walk the path', steps: [
      '<code>data["reviews"]</code> → the list of 3 reviews.',
      '<code>[1]</code> → the second review (lists count from 0): Ben’s “battery dies fast”.',
      '<code>["user"]["country"]</code> → <code>\'UK\'</code>.',
      'json_normalize: 3 nested reviews → a table of 3 rows with <code>user.country</code> as a column.',
    ] },
    note: { title: 'In AI', text: 'APIs, app exports and chat histories are almost always JSON. Chat training data is usually JSONL: one conversation per line.' },
    plain: [
      { term: 'JSON', means: 'A text format for data made of objects { "key": value } and lists [ … ].', everyday: 'A form where some boxes hold a whole smaller form.', ai: 'Every model API sends and receives JSON.' },
      { term: 'nested', means: 'Data inside data: an object or list that holds more objects or lists.', everyday: 'A box of envelopes, each envelope holding a letter.', ai: 'A review holds a user, which holds a country: you must flatten it.' },
      { term: 'json_normalize', means: 'A pandas function that turns nested JSON into a flat table, joining key names with dots.', everyday: 'Copying “user → country” into one column called user.country.', ai: 'Turns API replies into rows and columns ready for training.' },
      { term: 'JSON Lines (.jsonl)', means: 'A file with one complete JSON object on each line.', everyday: 'A diary with one entry per line, easy to add to at the end.', ai: 'The usual file format for fine-tuning and evaluation datasets.' },
    ],
    lines: span(CODE, '# 3 JSON', 'add("app"'),
    facts: [
      { label: 'Top level', value: 'dict' },
      { label: 'Reviews', value: '3' },
      { label: 'Path', value: '[1]["user"]["country"]' },
      { label: 'Value', value: "'UK'", hot: true },
    ],
    view: () => row(
      output(FILE_JSON, { title: 'app_reviews.json · the file', tone: (i) => (i >= 6 && i <= 8 ? 'hot' : '') }),
      col(
        codeBox(PY_JSON, 'python', 'read_json.py'),
        output(OUT_JSON, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 2 ? 'b' : '') }),
      ),
    ),
  },
  {
    label: 'API pages',
    title: 'An API, one page at a time',
    kind: 'Step',
    body: [
      'Many services hand out data through an <strong>API</strong>: your code sends a request, the server answers with JSON (the Python APIs lesson covers requests and status codes). A big collection is not sent in one reply. It is cut into <strong>pages</strong>, and you ask for them one by one.',
      'This API takes <code>page</code> and <code>per_page</code>. With <code>per_page=4</code>, its 10 reviews make 3 pages: 4, 4 and 2. Each reply says which page comes next in <code>next_page</code>; on the last page it is <code>null</code> (Python <code>None</code>). So the loop is: ask, keep the items, move to <code>next_page</code>, stop at None.',
      'Other APIs use <code>offset</code> and <code>limit</code>, or a <strong>cursor</strong> (a token like <code>after=abc123</code>). The loop is the same: keep asking until the reply says there is no more.',
    ],
    example: { steps: [
      'Page 1 → r1 to r4, next_page = 2.',
      'Page 2 → r5 to r8, next_page = 3.',
      'Page 3 → r9, r10, next_page = None → stop.',
      'Check: 4 + 4 + 2 = 10 items, and the API’s <code>total</code> is 10. They match.',
    ] },
    note: { title: 'In AI', text: 'App store reviews, support tickets and code hosting sites are all paged. Always compare your count with the total the API reports: a missed page silently shrinks the dataset.' },
    plain: [
      { term: 'API', means: 'A way for programs to ask another program for data, by sending requests to fixed addresses.', everyday: 'A takeaway counter: you order through a hatch and get a bag back.', ai: 'Data APIs feed datasets; model APIs answer prompts.' },
      { term: 'pagination / page', means: 'Splitting a long list into numbered chunks that are fetched one at a time.', everyday: 'A search engine showing results 1–10, then “next page”.', ai: 'Collecting 50,000 reviews means looping over hundreds of pages.' },
      { term: 'next_page = None', means: 'The reply’s way of saying “this was the last page”; JSON null becomes Python None.', everyday: 'The last page of a book has no “continued on” note.', ai: 'The loop’s stop signal; without it a collector never ends or ends early.' },
      { term: 'cursor', means: 'A token from the server that marks where the next page starts.', everyday: 'A bookmark the librarian hands you: “start here next time”.', ai: 'Large APIs use cursors so pages stay correct while new data arrives.' },
    ],
    lines: span(CODE, '# 4 + 5 API', 'page = body["next_page"]'),
    facts: [
      { label: 'per_page', value: '4' },
      { label: 'Pages', value: '3', hint: '4 + 4 + 2' },
      { label: 'Collected', value: '10 of 10', hot: true },
      { label: 'Stop when', value: 'next_page is None' },
    ],
    view: () => col(
      cells({ title: 'the 10 reviews on the server', sub: 'per_page=4 → page 1 (amber), 2 (blue), 3 (green)',
        items: apiTexts.map((_, i) => `r${i + 1}`), gapAfter: [3, 7], tone: (i) => (i < 4 ? 'a' : i < 8 ? 'b' : 'keep') }),
      row(
        codeBox(PY_PAGES, 'python', 'pages.py'),
        col(
          output(OUT_PAGES, { title: 'Output', tone: (i) => (i === 0 ? 'a' : i === 1 ? 'b' : i === 2 ? 'keep' : 'hot') }),
          callout('Stop signal: <code>next_page</code> is <strong>None</strong> on the last page.'),
        ),
      ),
    ),
  },
  {
    label: 'Rate limits',
    title: 'Rate limits: go slow, save every page',
    kind: 'Step',
    body: [
      'Servers cap how fast you may ask: a <strong>rate limit</strong>. This test server allows 3 calls per second. With no pause, calls 4 and 5 come within the same second and get <strong>429 Too Many Requests</strong>. (The Python APIs lesson shows how to retry a 429.) When you collect data, the better plan is to never hit the limit at all.',
      'So wait a fixed <strong>pause</strong> after every call: 1 s ÷ 3 calls ≈ 0.33 s, plus a small margin = <strong>0.35 s</strong>. Now all 5 pages come back 200, in 1.44 s.',
      'Second habit: <strong>save each page to disk</strong> as soon as it arrives (<code>raw/api/page_001.json</code>, …). On the next run, a saved page is read from disk, not fetched: run 2 below made no calls at all. If a long job stops at page 300 of 500, it restarts where it stopped.',
    ],
    example: { title: 'Plan a real job', steps: [
      '50,000 reviews at 100 per page = 500 pages.',
      '500 calls × 0.35 s = 175 s ≈ <strong>3 minutes</strong>.',
      'Without saving pages, every rerun costs another 500 calls and 3 minutes; with them, a rerun costs 0 calls.',
    ] },
    note: { title: 'Be polite', text: 'Send a clear User-Agent that names your project, collect at quiet hours, and never run many copies at once to get around a limit: that is how keys and IP addresses get blocked.' },
    plain: [
      { term: 'rate limit', means: 'The most calls a server accepts from you per second, minute or day.', everyday: 'A ticket machine that serves 3 people a minute.', ai: 'Every data and model API has one; your collector must stay under it.' },
      { term: '429 Too Many Requests', means: 'The status code for “too fast, slow down”; the request itself was fine.', everyday: '“Please wait, the counter is busy.”', ai: 'A collector that ignores 429s ends up with holes in the dataset.' },
      { term: 'pause (time.sleep)', means: 'time.sleep(0.35) makes the program wait 0.35 seconds before the next line.', everyday: 'Counting to three before knocking again.', ai: 'Spreads calls out so a long collection job never hits the limit.' },
      { term: 'cache', means: 'A saved copy of something you already fetched, used instead of fetching again.', everyday: 'Keeping a printed map instead of asking for directions every time.', ai: 'Saved raw pages make reruns free and keep a record of what the API said.' },
    ],
    lines: span(CODE, 'if not path.exists()', 'time.sleep(0.35)'),
    facts: [
      { label: 'Limit', value: '3 calls / s' },
      { label: 'No pause', value: '3 × 200, 2 × 429' },
      { label: 'Pause 0.35 s', value: '5 × 200', hint: '1.44 s', hot: true },
      { label: 'Rerun', value: '0 calls', hint: 'from disk' },
    ],
    view: () => row(
      codeBox(PY_PACE, 'python', 'pace.py'),
      col(
        output(OUT_PACE, { title: 'Output', tone: (i) => (i === 4 || i === 5 ? 'drop' : i === 0 || i === 6 ? 'b' : 'keep') }),
        output(OUT_CACHE, { title: 'cache.py · run twice', tone: (i) => (i === 1 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Scraping',
    title: 'Web pages: pull data out of HTML',
    kind: 'Step',
    body: [
      'A web page is <strong>HTML</strong>: text wrapped in <strong>tags</strong> like <code>&lt;p&gt;…&lt;/p&gt;</code>. Tags carry <strong>attributes</strong>: <code>class="review"</code> says what a part is, <code>data-id="f1"</code> gives it an id. <strong>Scraping</strong> means downloading a page and picking out the parts you need.',
      '<strong>BeautifulSoup</strong> (<code>bs4</code>) parses the HTML into a tree you can search. <code>soup.select("div.review")</code> uses a <strong>CSS selector</strong>: every <code>div</code> with class <code>review</code>. The ad has class <code>ad</code>, so it is skipped. Inside each review, <code>get_text(strip=True)</code> gives the text without extra spaces, and counting <code>★</code> gives the stars.',
      'Scrapers are fragile: if the site renames <code>review</code> to <code>post</code>, <code>select</code> quietly returns nothing. Check the count on every run, and use an API instead when the site offers one.',
    ],
    example: { steps: [
      '<code>div.review</code> matches f1, f2, f3; <code>div.ad</code> does not match.',
      'f1: text “Camera is amazing at night”; “★★★★★” has 5 ★ → 5 stars.',
      'f2: “★★☆☆☆” has 2 filled ★ (☆ is a different character) → 2.',
      '3 reviews kept, 1 ad skipped.',
    ] },
    note: { title: 'Before you scrape', text: 'Check robots.txt and the site’s terms first (step 10), and save the raw HTML: if your parsing has a bug, you can parse the saved page again without downloading it.' },
    plain: [
      { term: 'HTML tag', means: 'A marker like <p> … </p> that wraps a part of a web page and says what it is.', everyday: 'Labels on boxes in a move: “kitchen”, “books”.', ai: 'Scrapers find the data by the tags around it.' },
      { term: 'attribute (class, data-id)', means: 'Extra information inside a tag, written name="value".', everyday: 'A sticker on a box saying “fragile” or “box 3”.', ai: 'class="review" tells your scraper which parts are reviews.' },
      { term: 'parse / BeautifulSoup', means: 'Parsing turns raw text into a structure you can search; BeautifulSoup does it for HTML.', everyday: 'Turning a pile of loose pages into a book with chapters.', ai: 'Lets you pull text out of web pages for RAG or training.' },
      { term: 'CSS selector (div.review)', means: 'A short pattern that picks tags: tag name, then .class.', everyday: '“Every red box in the kitchen.”', ai: 'One selector line can pull thousands of items from a page.' },
    ],
    lines: span(CODE, 'html = requests.get', 'add("forum"'),
    facts: [
      { label: 'Blocks on page', value: '4' },
      { label: 'div.review', value: '3', hot: true },
      { label: 'Skipped', value: '1 ad' },
      { label: 'Stars', value: 'count of ★' },
    ],
    view: () => row(
      output(FILE_HTML, { title: 'GET /forum · the HTML', tone: (i) => (i >= 10 && i <= 12 ? 'drop' : [2, 6, 13].includes(i) ? 'hot' : '') }),
      col(
        codeBox(PY_SCRAPE, 'python', 'scrape.py'),
        output(OUT_SCRAPE, { title: 'Output', tone: () => 'keep' }),
      ),
    ),
  },
  {
    label: 'Logs',
    title: 'Logs: labels people give without trying',
    kind: 'Step',
    body: [
      'A <strong>log</strong> is a file of lines an app writes while it runs: the time, a level (<code>INFO</code>, <code>ERROR</code>) and what happened. This chatbot logs when an answer is shown, and when the user clicks thumbs up or thumbs down.',
      'Those clicks are labels for free: thumbs up = a good answer (1), thumbs down = a bad one (0). This is <strong>implicit feedback</strong>: people label while they simply use the app. A <strong>regular expression</strong> (regex) finds the lines that fit a pattern and pulls out the parts in round brackets: <code>m[1]</code> is the answer id, <code>m[2]</code> the event.',
      '8 lines in, 3 labels out. <code>shown</code>, <code>copied</code> and the <code>ERROR</code> line do not match. “Copied” may mean the answer helped, but it is not a clear yes or no, so this rule leaves it out. Deciding what counts as a label is part of the job.',
    ],
    example: { steps: [
      'Line 2: <code>answer=q1 event=thumbs_up</code> matches → m[1] = <code>q1</code>, m[2] = <code>thumbs_up</code> → label 1.',
      'Line 4: <code>answer=q2 event=thumbs_down</code> → label 0.',
      'Line 5: <code>ERROR model timeout</code> has no <code>answer=</code> → no match, skipped.',
      'Kept 3 of 8 lines: 2 good answers, 1 bad.',
    ] },
    note: { title: 'In AI', text: 'Chat products collect preference data this way: thumbs, retries, which of two answers the user picked. It is noisy: most people never click, and those who do are often very happy or very annoyed.' },
    plain: [
      { term: 'log', means: 'A text file an app adds a line to every time something happens.', everyday: 'A ship’s logbook: time, what happened.', ai: 'Logs of real use become training and test data.' },
      { term: 'regex (regular expression)', means: 'A pattern for text: \\w+ means “one or more letters, digits or _”; ( ) marks a part to keep.', everyday: 'A stencil: only text with this exact shape shows through.', ai: 'Pulls fields out of logs, file names and messy text.' },
      { term: 'm[1], m[2] (groups)', means: 'The text matched by the 1st and 2nd ( ) of the pattern.', everyday: 'Filling in two blanks on a form from one sentence.', ai: 'Turns one log line into the fields of one example.' },
      { term: 'implicit feedback', means: 'Labels taken from what people do (click, copy, skip), not from asking them.', everyday: 'Guessing a dish was good because the plate came back empty.', ai: 'Cheap and plentiful, but noisier than labels people write on purpose.' },
    ],
    lines: span(CODE, '# 7 logs', 'for m in map'),
    facts: [
      { label: 'Log lines', value: '8' },
      { label: 'Matched', value: '3', hot: true },
      { label: 'Labels', value: '1, 0, 1' },
      { label: 'Skipped', value: 'shown, copied, ERROR' },
    ],
    view: () => col(
      row(
        output(FILE_LOG, { title: 'app.log', tone: (i) => (i === 1 || i === 7 ? 'keep' : i === 3 ? 'null' : i === 4 ? 'drop' : '') }),
        codeBox(PY_LOGS, 'python', 'logs.py'),
      ),
      output(OUT_LOGS, { title: 'Output', tone: (i) => (i === 1 ? 'null' : i === 3 ? 'hot' : 'keep') }),
    ),
  },
  {
    label: 'Labels',
    title: 'Labels: the right answers, checked',
    kind: 'Concept',
    body: [
      'Labels come from three places. A <strong>rule</strong> on data you already have: 4–5 stars = pos, 1–2 = neg, 3 = neu (fast and free, but a weak label: some 5-star reviews are sarcastic). <strong>People</strong> who label by hand, following a written <strong>guideline</strong>. And <strong>implicit</strong> labels from logs, as in the last step.',
      'People disagree. Two people labelled the same 10 reviews and gave the same label 8 times: <strong>80% agreement</strong>. But some agreement happens by pure luck. <strong>Cohen’s kappa</strong> takes the luck out: 1 means perfect, 0 means no better than luck. Here it is <strong>0.66</strong>: good, not great.',
      'The two disagreements show where the guideline is unclear: is “works fine” positive or neutral? Write the answer into the guideline, and label again.',
    ],
    example: { title: 'Kappa by hand', steps: [
      'Seen: 8 of 10 agree → p<sub>o</sub> = 0.80.',
      'Luck: each person said pos 5 times, neg 4, neu 1 → p<sub>e</sub> = 0.5·0.5 + 0.4·0.4 + 0.1·0.1 = 0.42.',
      'κ = (p<sub>o</sub> − p<sub>e</sub>) / (1 − p<sub>e</sub>) = (0.80 − 0.42) / 0.58 = 0.38 / 0.58 ≈ <strong>0.66</strong>.',
    ] },
    note: { title: 'In AI', text: 'Measure agreement before you train. If people agree only 70% of the time, test scores much above that mostly measure luck: the labels themselves are not consistent.' },
    plain: [
      { term: 'annotator / guideline', means: 'An annotator is a person who adds labels; the guideline is the written rulebook they follow.', everyday: 'Exam markers with one shared marking scheme.', ai: 'Clear guidelines are how teams get consistent labels at scale.' },
      { term: 'weak label', means: 'A label made by a cheap rule; usually right, sometimes wrong.', everyday: 'Guessing a film is good from its poster.', ai: 'Stars → sentiment is a weak label; people check a sample of it.' },
      { term: 'agreement (pₒ)', means: 'The share of examples where two people gave the same label: 8 of 10 = 0.80.', everyday: 'Two referees making the same call 8 times out of 10.', ai: 'The first check on any new labelled dataset.' },
      { term: 'Cohen’s kappa (κ, pₑ)', means: 'Agreement with luck removed: κ = (pₒ − pₑ) / (1 − pₑ), where pₑ is the agreement expected by chance.', everyday: 'Two people guessing coin flips agree half the time without any skill.', ai: '0.6–0.8 is usually called good; below 0.4, fix the guideline first.' },
    ],
    lines: span(CODE, '# 8 labels', 'df["label"]'),
    facts: [
      { label: 'Reviews', value: '10' },
      { label: 'Agree', value: '8 of 10', hint: '0.80' },
      { label: 'By luck', value: '0.42' },
      { label: 'Kappa', value: '0.66', hot: true },
    ],
    view: () => row(
      table({ title: 'two people label the API reviews', cols: ['text', 'A', 'B'], wave: true,
        rows: apiTexts.map((t, i) => [t, annA[i], annB[i]]),
        cellTone: (i, j) => (j === 0 ? '' : labelTone(j === 1 ? annA[i] : annB[i])),
        check: { head: 'same?', cell: (i) => (annA[i] === annB[i] ? '✓' : '✗'), tone: (i) => (annA[i] === annB[i] ? 'keep' : 'drop') } }),
      col(
        codeBox(PY_LABELS, 'python', 'labels.py'),
        output(OUT_LABELS, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') }),
        callout('Disagree: “works fine” and “ok for the price”. pos or neu? → add a rule to the guideline.'),
      ),
    ),
  },
  {
    label: 'Sampling',
    title: 'Sampling: which examples you take matters',
    kind: 'Concept',
    body: [
      'You rarely collect or label everything: you take a <strong>sample</strong>. Here the API lists 200 reviews <strong>newest first</strong>, and the newest 50 came after a buggy app update. Taking the first 40 is easy, but it is <strong>biased</strong>: 68% of them are negative, while only 32% of all 200 are. A model trained on that sample would think most customers are unhappy.',
      'A <strong>random sample</strong> gives every review the same chance: 35%, close to the true 32%. A <strong>stratified sample</strong> takes the same share from each group (here 20% of each label), so the mix matches exactly: 32%.',
      'Bias also comes from who is in the data at all: only people who bother to write reviews, a forum used mostly in one country, only daytime logs. Write down where the data came from and who is missing.',
    ],
    example: { steps: [
      'All 200: 63 negative → 63 / 200 = 32%.',
      'First 40 (the newest): 27 negative → 27 / 40 = 68%.',
      'Random 40: 14 / 40 = 35%. Stratified 40: 13 neg + 27 pos → 13 / 40 = 32%.',
    ] },
    note: { title: 'In AI', text: 'Sampling bias is a classic reason a model scores well in testing and fails in real use: it learned from data that did not look like the real world.' },
    plain: [
      { term: 'sample', means: 'A smaller set taken from all the data, used in place of all of it.', everyday: 'Tasting one spoon to judge the whole pot of soup.', ai: 'You label or train on a sample when the full data is too big or too costly.' },
      { term: 'sampling bias', means: 'When the way you picked the sample makes it unlike the whole.', everyday: 'Judging a city’s weather from photos all taken in summer.', ai: 'A model learns the bias: here, “customers are mostly unhappy”.' },
      { term: 'random sample (random_state)', means: 'Each item has the same chance to be picked; random_state=1 fixes the dice so you get the same pick every run.', everyday: 'Drawing names from a hat.', ai: 'The default way to pick examples to label or to test on.' },
      { term: 'stratified sample', means: 'Taking the same share from each group, so the group mix stays the same.', everyday: 'Polling 10% of each class in a school, not just the loudest class.', ai: 'Keeps rare labels present in small samples and test sets.' },
    ],
    lines: span(CODE, '# 9 sampling', 'check.to_csv'),
    facts: [
      { label: 'All 200', value: '32% neg' },
      { label: 'First 40', value: '68% neg', hint: 'biased' },
      { label: 'Random 40', value: '35% neg' },
      { label: 'Stratified 40', value: '32% neg', hot: true },
    ],
    view: () => row(
      codeBox(PY_SAMPLE, 'python', 'sampling.py'),
      col(
        miniDots({ title: 'newest 40', sub: 'rose = negative', bits: NEG.slice(0, 40), cols: 20 }),
        miniDots({ title: 'the other 160', bits: NEG.slice(40), cols: 20 }),
        output(OUT_SAMPLE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  {
    label: 'Allowed?',
    title: 'Allowed? robots.txt, licences, privacy',
    kind: 'Concept',
    body: [
      'Being able to download data does not mean you may use it. Check three things first. <strong>robots.txt</strong>: a file at the root of a site listing paths that bots should not visit. <code>urllib.robotparser</code> reads it: <code>/forum</code> is allowed, <code>/private/users</code> is not. Also read the site’s terms: many forbid scraping or AI training even where robots.txt allows it.',
      '<strong>Licence</strong>: the terms for reusing data. Your own company data follows your privacy policy. CC BY 4.0 means use it, with credit; CC BY-SA also asks you to share changes under the same licence. No licence stated means all rights reserved: ask first.',
      '<strong>Personal data</strong> (names, emails, phone numbers): collect only what you need, mask it in text, and replace names with a <strong>pseudonym</strong>. A salted hash gives the same code for the same person (Sara → <code>u_352d1c38</code> both times) without storing the name. Laws such as the EU’s GDPR apply to personal data.',
    ],
    example: { steps: [
      '<code>can_fetch("my-bot", …/private/users)</code> → False: robots.txt says <code>Disallow: /private/</code>.',
      'Email pattern finds <code>sara.k@example.com</code> → <code>[EMAIL]</code>; phone pattern finds <code>0301 555 1234</code> → <code>[PHONE]</code>.',
      '“6.1 inch, 128 GB” has no 9+ digit run → left alone.',
    ] },
    note: { title: 'Watch out', text: 'This is a starting checklist, not legal advice. When the data is about real people, or the licence is unclear, ask before you collect.' },
    plain: [
      { term: 'robots.txt', means: 'A text file at a site’s root that tells bots which paths to stay out of.', everyday: 'A “staff only” sign on a door.', ai: 'Well-behaved crawlers, including AI training crawlers, read it first.' },
      { term: 'licence (CC BY, CC BY-SA)', means: 'The terms for reusing data. CC BY: give credit. CC BY-SA: credit, and share changes under the same terms.', everyday: 'A recipe you may cook from if you say whose recipe it is.', ai: 'Decides whether a dataset may be used to train, and how.' },
      { term: 'PII (personal data)', means: 'Information that points to a person: name, email, phone, address.', everyday: 'Anything that would let a stranger find or call you.', ai: 'Models can memorise PII and repeat it, so remove it before training.' },
      { term: 'pseudonym (salted hash)', means: 'A code that replaces a name; the salt is a secret added before hashing so outsiders cannot rebuild it.', everyday: 'Calling a patient “P-17” in a study.', ai: 'Keeps “same user” links across rows without storing who the user is.' },
    ],
    lines: [...span(CODE, 'robots = RobotFileParser', 'robots.can_fetch'), ...span(CODE, '# 10 privacy', 'str.replace(PHONE')],
    facts: [
      { label: '/forum', value: 'allowed' },
      { label: '/private/users', value: 'not allowed' },
      { label: 'Emails, phones', value: 'masked', hot: true },
      { label: 'Names', value: 'pseudonyms' },
    ],
    view: () => col(
      table({ title: 'licence → may you train on it?', cols: ['source', 'licence / terms', 'train on it?'], wave: true,
        rows: [['shop export', 'our own data', 'if our privacy policy allows'], ['forum', 'CC BY-SA 4.0', 'yes: credit + share-alike'],
          ['review API', 'API terms', 'read the terms first'], ['news site', 'all rights reserved', 'no: ask first']],
        check: { head: '', cell: (i) => (i === 3 ? '✗' : i === 1 ? '✓' : '?'), tone: (i) => (i === 3 ? 'drop' : i === 1 ? 'keep' : '') } }),
      row(
        codeBox(PY_PRIV, 'python', 'privacy.py'),
        col(
          output(OUT_ROBOTS, { title: 'robots.txt has Disallow: /private/', tone: (i) => (i === 0 ? 'keep' : 'drop') }),
          output(OUT_PRIV, { title: 'privacy.py · output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') }),
        ),
      ),
    ),
  },
  {
    label: 'Raw folder',
    title: 'Keep the raw data, untouched, with a manifest',
    kind: 'Result',
    body: [
      'Last rule: save the <strong>raw data</strong> exactly as it arrived, in a folder named by date, and never edit it. Cleaning (the next lesson) reads from raw and writes new files. If a cleaning step has a bug, you rerun it from raw instead of collecting everything again.',
      '<code>collect.py</code> (the Code panel) does every step of this lesson in one run. It copies the files into <code>data/raw/2026-12-10/</code>, saves the API pages and the HTML, and writes a <strong>manifest</strong>: when it ran, rows per source, and a <strong>SHA-256</strong> fingerprint of every file. If a raw file ever changes, its fingerprint changes too, so you can tell.',
      'The result is <code>data/reviews.jsonl</code>: 21 rows, one JSON object per line, each with source, id, text, stars and label. Formats: CSV for flat tables people open in a spreadsheet; JSONL for text and nested data; Parquet for big tables (pandas <code>to_parquet</code> needs the pyarrow package, not installed here, so not run).',
    ],
    example: { steps: [
      'Rows: api 10 + shop 5 + app 3 + forum 3 = <strong>21</strong>.',
      'Labels from stars: pos 10, neg 8, neu 3 (10 + 8 + 3 = 21).',
      'Raw: 7 files + manifest.json; 6 random rows go to <code>to_check.csv</code> for people to check.',
    ] },
    note: { title: 'In AI', text: 'Data versioning tools (DVC, lakeFS, dataset hubs) do the same at scale: raw data never changes, and every model can say exactly which data it was trained on.' },
    plain: [
      { term: 'raw data', means: 'Data exactly as it came from the source, before any change.', everyday: 'The original receipts, kept in a box even after you typed them up.', ai: 'Lets you rebuild the dataset when cleaning rules change.' },
      { term: 'manifest', means: 'A small file listing what a folder holds: files, counts, dates, sources.', everyday: 'The packing list stuck on a delivery box.', ai: 'Shows which data a model was trained on, months later.' },
      { term: 'SHA-256 (fingerprint)', means: 'A function that turns a file into a long code; any change to the file gives a different code.', everyday: 'A wax seal: if it is broken, someone opened the letter.', ai: 'Proves a dataset file is the same one used before.' },
      { term: 'Parquet', means: 'A compact binary file format that stores a table column by column.', everyday: 'A filing cabinet with one drawer per column: open only the drawers you need.', ai: 'Big training tables are usually stored as Parquet.' },
    ],
    lines: span(CODE, '# 11 store', 'print("feedback labels'),
    facts: [
      { label: 'Rows', value: '21', hot: true },
      { label: 'Sources', value: 'api 10 · shop 5 · app 3 · forum 3' },
      { label: 'Labels', value: 'pos 10 · neg 8 · neu 3' },
      { label: 'Raw files', value: '7 + manifest' },
    ],
    view: () => row(
      output(TREE, { title: 'data/ after one run', tone: (i) => (i === 2 ? 'hot' : i === 10 ? 'a' : i === 12 ? 'keep' : '') }),
      col(
        output(OUT_COLLECT, { title: 'python3 collect.py', tone: (i) => (i === 0 ? 'hot' : i === 8 ? 'keep' : '') }),
        output(OUT_JSONL, { title: 'head -2 data/reviews.jsonl' }),
      ),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about collecting data',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Interviewers use these to see whether you think about where data comes from before you train: 4 (scraping rules), 6 (label quality), 7 (sampling bias) and 8 (personal data) come up most.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'Never say you would scrape a site or use user data “because it is public”. Say you would check the terms, the licence and the privacy rules first.' },
    view: () => row(col(...DC_QA.slice(0, 5)), col(...DC_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise yourself before you look at the answers. All five run offline with the csv, re and hashlib modules, pandas and scikit-learn; the output under the code is the script’s real output.',
      'Exercise 1 is the classic CSV bug: a naive split counts 6 fields where there are 4. Exercise 4 shows why kappa is lower than raw agreement: some of that agreement would happen by chance.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Add a sixth step to collect.py that writes these practice results into data/raw with the others, then rerun it and check that only the new file’s fingerprint is added to the manifest.' },
    lines: span(CODE, '# 12 practice', 'print("P5"'),
    view: () => row(
      col(...DC_PRACTICE_CARDS),
      col(
        codeBox(DC_PY_PRACTICE, 'python', 'practice.py'),
        output(DC_OUT_PRACTICE, { title: 'Answers', tone: (i) => (i === 3 ? 'keep' : '') }),
      ),
    ),
  },
  ],
};
