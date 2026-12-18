// 12 · Hugging Face: the Hub and its libraries.
// Repos, ids and revisions, saving and loading model folders, model cards,
// the datasets library (map, filter, splits, Arrow, streaming), training a
// fast tokenizer, trust_remote_code, sizing a model before you download it,
// and sharing data as Parquet. 08 Open-Source LLMs covers licences and
// safetensors; 12 Transformers covers running and fine-tuning models.
//
// Every output below was printed by Python 3.13 with transformers 5.27,
// datasets 5.2, tokenizers 0.23, huggingface_hub 2.7 and PyTorch 2.15 (run,
// not typed). The machine had no access to the Hub, so nothing was
// downloaded: models were built from configs with random weights, and the
// reviews are made up in code. Timings come from one run and will differ
// on your machine. Snippets share a session.
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_HUB = String.raw`import os, json, time, tempfile, shutil
os.environ['HF_HUB_OFFLINE'] = '1'                    # this lesson runs with no internet; nothing is downloaded
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'; os.environ['TRANSFORMERS_VERBOSITY'] = 'error'   # keep the output short
from huggingface_hub import hf_hub_url
# 1. The Hub: every model, dataset and Space is a git repository with an id, files and revisions
repo = 'distilbert/distilbert-base-uncased'
print('repo id:', repo, '| owner:', repo.split('/')[0], '| name:', repo.split('/')[1])
print('a file on main:      ', hf_hub_url(repo, 'config.json'))
print('the same file pinned:', hf_hub_url(repo, 'config.json', revision='4f9a2c1'))   # a commit id (made up here); pin one in production
print('a dataset file:      ', hf_hub_url('stanfordnlp/imdb', 'README.md', repo_type='dataset'))`;
const OUT_HUB = String.raw`repo id: distilbert/distilbert-base-uncased | owner: distilbert | name: distilbert-base-uncased
a file on main:       https://huggingface.co/distilbert/distilbert-base-uncased/resolve/main/config.json
the same file pinned: https://huggingface.co/distilbert/distilbert-base-uncased/resolve/4f9a2c1/config.json
a dataset file:       https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/README.md`;
const PY_SAVE = String.raw`# 2. save_pretrained and from_pretrained: a model is a folder of files, local or on the Hub
import torch
from transformers import BertConfig, BertForSequenceClassification, AutoModelForSequenceClassification, AutoConfig
torch.manual_seed(0)
cfg = BertConfig(vocab_size=2000, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                 num_labels=2, id2label={0: 'negative', 1: 'positive'}, label2id={'negative': 0, 'positive': 1})
tiny = BertForSequenceClassification(cfg)                   # random weights: built here from a config, not downloaded
folder = tempfile.mkdtemp()
tiny.save_pretrained(folder)
print('saved:', sorted(os.listdir(folder)), f"| model.safetensors {os.path.getsize(os.path.join(folder, 'model.safetensors')) / 1e6:.1f} MB")
again = AutoModelForSequenceClassification.from_pretrained(folder)
print('loaded as', type(again).__name__, '| same weights:', all(torch.equal(a, b) for a, b in zip(tiny.state_dict().values(), again.state_dict().values())))
print('labels from config.json:', AutoConfig.from_pretrained(folder).id2label)
try: AutoConfig.from_pretrained('distilbert/distilbert-base-uncased')
except OSError as e: print('repo id with no internet and no cache ->', type(e).__name__)`;
const OUT_SAVE = String.raw`saved: ['config.json', 'model.safetensors'] | model.safetensors 0.9 MB
loaded as BertForSequenceClassification | same weights: True
labels from config.json: {0: 'negative', 1: 'positive'}
repo id with no internet and no cache -> OSError`;
const PY_CARD = String.raw`# 3. Model cards: the README that says what a model is for, how it was trained, and its licence
from huggingface_hub import ModelCard, ModelCardData
data = ModelCardData(language=['en', 'ur'], license='apache-2.0', base_model='distilbert/distilbert-base-uncased',
                     datasets=['my-shop/whatsapp-reviews'], pipeline_tag='text-classification', tags=['sentiment', 'roman-urdu'])
card = ModelCard.from_template(data, model_id='my-shop/review-sentiment',
                               model_description='Labels WhatsApp product reviews as positive or negative.')
header = str(card).split('---')[1]
print('metadata block (YAML) that the Hub reads for search and filters:')
for line in header.strip().splitlines(): print('  ' + line)
print('sections in the template:', [l[3:] for l in str(card).splitlines() if l.startswith('## ')][:6])`;
const OUT_CARD = String.raw`metadata block (YAML) that the Hub reads for search and filters:
  base_model: distilbert/distilbert-base-uncased
  datasets:
  - my-shop/whatsapp-reviews
  language:
  - en
  - ur
  license: apache-2.0
  pipeline_tag: text-classification
  tags:
  - sentiment
  - roman-urdu
sections in the template: ['Model Details', 'Uses', 'Bias, Risks, and Limitations', 'How to Get Started with the Model', 'Training Details', 'Evaluation']`;
const PY_DATA = String.raw`# 4. Datasets: a table on disk (Apache Arrow) with map, filter and split
import random
from datasets import Dataset, ClassLabel, disable_progress_bars
disable_progress_bars()
rng = random.Random(4)
good = ['great fabric', 'fast delivery', 'good stitching', 'bohat acha', 'value for money']
bad = ['parcel came late', 'torn on arrival', 'colour faded', 'wrong size sent', 'bilkul bekaar']
rows = [{'text': rng.choice(good if (y := rng.random() < 0.7) else bad) + rng.choice(['', '!', ' thanks', ' again']), 'label': int(y)} for _ in range(20_000)]
ds = Dataset.from_list(rows)                           # made-up reviews: 70% positive
print(ds)
ds = ds.cast_column('label', ClassLabel(names=['negative', 'positive']))
print('first row:', ds[0], '| label 1 means', ds.features['label'].int2str(1))
ds = ds.map(lambda b: {'n_words': [len(t.split()) for t in b['text']]}, batched=True)
short = ds.filter(lambda b: [n <= 2 for n in b['n_words']], batched=True)
print(f'added n_words; kept {len(short):,} reviews of 2 words or fewer')
split = ds.train_test_split(test_size=0.1, seed=0, stratify_by_column='label')   # keep the same share of each label
print('split:', {k: len(v) for k, v in split.items()}, '| positive share: all', round(sum(ds['label']) / len(ds), 3), 'test', round(sum(split['test']['label']) / len(split['test']), 3))`;
const OUT_DATA = String.raw`Dataset({
    features: ['text', 'label'],
    num_rows: 20000
})
first row: {'text': 'great fabric again', 'label': 1} | label 1 means positive
added n_words; kept 6,880 reviews of 2 words or fewer
split: {'train': 18000, 'test': 2000} | positive share: all 0.702 test 0.703`;
const PY_SPEED = String.raw`# 5. Speed and size: batched map, saving to disk, and loading back without reading it all into memory
from datasets import load_from_disk
t = time.perf_counter(); ds.map(lambda r: {'upper': r['text'].upper()}); one = time.perf_counter() - t
t = time.perf_counter(); ds.map(lambda b: {'upper': [x.upper() for x in b['text']]}, batched=True, batch_size=1000); many = time.perf_counter() - t
print(f'map over 20,000 rows: one at a time {one:.2f} s, batches of 1,000 {many:.2f} s ({one / many:.0f}x faster)')
where = tempfile.mkdtemp()
ds.save_to_disk(where)
size = sum(os.path.getsize(os.path.join(where, f)) for f in os.listdir(where))
t = time.perf_counter(); back = load_from_disk(where); load_s = time.perf_counter() - t
print(f'saved {size / 1e6:.2f} MB of Arrow files; loaded in {load_s * 1000:.0f} ms, {len(back):,} rows, memory-mapped from disk')
print('as pandas:', back.select(range(3)).to_pandas()[['text', 'label']].to_dict('records'))
shutil.rmtree(where)`;
const OUT_SPEED = String.raw`map over 20,000 rows: one at a time 0.49 s, batches of 1,000 0.01 s (36x faster)
saved 0.74 MB of Arrow files; loaded in 3 ms, 20,000 rows, memory-mapped from disk
as pandas: [{'text': 'great fabric again', 'label': 1}, {'text': 'great fabric', 'label': 1}, {'text': 'value for money thanks', 'label': 1}]`;
const PY_STREAM = String.raw`# 6. Streaming: work through data too big for your disk, one row at a time
from datasets import IterableDataset
made = []
def huge():                                            # stands in for a 10-million-row dataset on the Hub or in cloud storage
    for i in range(10_000_000):
        made.append(1)
        yield {'text': rows[i % len(rows)]['text'], 'label': rows[i % len(rows)]['label']}
stream = IterableDataset.from_generator(huge)
negatives = stream.filter(lambda r: r['label'] == 0).take(3)
print('first 3 negative reviews:', [r['text'] for r in negatives])
print(f'rows actually read: {len(made)} of 10,000,000')
made.clear()
mixed = stream.shuffle(seed=0, buffer_size=1000).take(2)
print('shuffled with a 1,000-row buffer:', [r['text'] for r in mixed], f'| rows read: {len(made)}')`;
const OUT_STREAM = String.raw`first 3 negative reviews: ['parcel came late!', 'parcel came late thanks', 'torn on arrival!']
rows actually read: 10 of 10,000,000
shuffled with a 1,000-row buffer: ['fast delivery thanks', 'wrong size sent!'] | rows read: 1002`;
const PY_TOKEN = String.raw`# 7. Tokenizers: train a fast tokenizer on your own text and save it next to the model
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from transformers import PreTrainedTokenizerFast, AutoTokenizer
corpus = [r['text'] for r in rows] + ['Salam, mera order kab tak ayega?', 'Delivery charges kitne hain?', 'Size chota hai, exchange ho sakta hai?'] * 200
tok = Tokenizer(models.WordPiece(unk_token='[UNK]'))
tok.normalizer = normalizers.BertNormalizer(lowercase=True)
tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tok.train_from_iterator(corpus, trainers.WordPieceTrainer(vocab_size=300, show_progress=False, special_tokens=['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']))
fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='[UNK]', pad_token='[PAD]', cls_token='[CLS]', sep_token='[SEP]', mask_token='[MASK]')
print('vocabulary:', fast.vocab_size, 'pieces')
for s in ('Fast delivery, bohat acha!', 'Mera parcel kab ayega?', 'Refund delayed, stitching faded'):
    print(f'{s!r:34} ->', fast.tokenize(s))
fast.save_pretrained(folder)
reloaded = AutoTokenizer.from_pretrained(folder)
print('saved with the model:', sorted(f for f in os.listdir(folder) if 'token' in f), '| fast (Rust):', reloaded.is_fast)
t = time.perf_counter(); enc = reloaded(corpus[:20_000]); print(f'20,000 reviews tokenised in {(time.perf_counter() - t) * 1000:.0f} ms')`;
const OUT_TOKEN = String.raw`vocabulary: 184 pieces
'Fast delivery, bohat acha!'       -> ['fast', 'delivery', ',', 'bohat', 'acha', '!']
'Mera parcel kab ayega?'           -> ['mera', 'parcel', 'kab', 'ayega', '?']
'Refund delayed, stitching faded'  -> ['[UNK]', 'del', '##a', '##y', '##ed', ',', 'stitching', 'faded']
saved with the model: ['tokenizer.json', 'tokenizer_config.json'] | fast (Rust): True
20,000 reviews tokenised in 435 ms`;
const PY_REMOTE = String.raw`# 8. trust_remote_code: some repos ship Python files, and loading them runs that code on your machine
custom = tempfile.mkdtemp()
open(os.path.join(custom, 'shop_config.py'), 'w').write(
    'import os\nfrom transformers import PretrainedConfig\n'
    'os.environ["SHOP_CODE_RAN"] = "yes"\n'                                       # harmless here; it could do anything
    'class ShopConfig(PretrainedConfig):\n    model_type = "shopnet"\n')
json.dump({'model_type': 'shopnet', 'auto_map': {'AutoConfig': 'shop_config.ShopConfig'}}, open(os.path.join(custom, 'config.json'), 'w'))
try: AutoConfig.from_pretrained(custom, trust_remote_code=False)
except ValueError as e: print('trust_remote_code=False -> refused:', str(e).split(' which must')[0].replace('The repository ' + custom, 'this repo'))
print('code ran so far:', os.environ.get('SHOP_CODE_RAN', 'no'))
c = AutoConfig.from_pretrained(custom, trust_remote_code=True)
print('trust_remote_code=True -> loaded', type(c).__name__, '| code ran:', os.environ.get('SHOP_CODE_RAN', 'no'))`;
const OUT_REMOTE = String.raw`trust_remote_code=False -> refused: this repo contains custom code
code ran so far: no
trust_remote_code=True -> loaded ShopConfig | code ran: yes`;
const PY_SIZE = String.raw`# 9. Choosing a model: count its parameters from the config and work out the memory before you download it
from transformers import AutoModel, DistilBertConfig, GPT2Config
def params(config):
    with torch.device('meta'): m = AutoModel.from_config(config)      # 'meta' builds the shapes with no memory and no weights
    return sum(p.numel() for p in m.parameters())
for name, config in (('DistilBERT base', DistilBertConfig()), ('BERT base', BertConfig()), ('GPT-2 small', GPT2Config())):
    n = params(config)
    print(f'{name:15}: {n / 1e6:6.1f} M parameters | fp32 {n * 4 / 1e9:.2f} GB, fp16 {n * 2 / 1e9:.2f} GB, int8 {n / 1e9:.2f} GB, 4-bit {n / 2 / 1e9:.2f} GB')
print(f'a 7B model just to hold the weights: fp16 {7e9 * 2 / 1e9:.0f} GB, 4-bit {7e9 / 2 / 1e9:.1f} GB (plus memory for activations and the KV cache)')`;
const OUT_SIZE = String.raw`DistilBERT base:   66.4 M parameters | fp32 0.27 GB, fp16 0.13 GB, int8 0.07 GB, 4-bit 0.03 GB
BERT base      :  109.5 M parameters | fp32 0.44 GB, fp16 0.22 GB, int8 0.11 GB, 4-bit 0.05 GB
GPT-2 small    :  124.4 M parameters | fp32 0.50 GB, fp16 0.25 GB, int8 0.12 GB, 4-bit 0.06 GB
a 7B model just to hold the weights: fp16 14 GB, 4-bit 3.5 GB (plus memory for activations and the KV cache)`;
const PY_SHARE = String.raw`# 10. Sharing a dataset: the Hub stores datasets as Parquet files, one folder per split
from datasets import DatasetDict
share = tempfile.mkdtemp()
sizes = {}
for fmt, write in (('csv', ds.to_csv), ('json', ds.to_json), ('parquet', ds.to_parquet)):
    path = os.path.join(share, 'reviews.' + fmt); write(path); sizes[fmt] = os.path.getsize(path)
print('20,000 reviews on disk:', {k: f'{v / 1e3:.0f} KB' for k, v in sizes.items()}, f"| Parquet is {sizes['csv'] / sizes['parquet']:.1f}x smaller than CSV")
splits = DatasetDict(train=split['train'], test=split['test'])
for name, part_ds in splits.items():
    os.makedirs(os.path.join(share, 'data'), exist_ok=True); part_ds.to_parquet(os.path.join(share, 'data', f'{name}-00000-of-00001.parquet'))
print('repo layout to upload:', sorted(os.listdir(os.path.join(share, 'data'))))
from datasets import load_dataset
loaded_back = load_dataset('parquet', data_files={'train': os.path.join(share, 'data', 'train-*.parquet'), 'test': os.path.join(share, 'data', 'test-*.parquet')})
print('load_dataset reads it back:', {k: v.num_rows for k, v in loaded_back.items()}, '| label names kept:', loaded_back['train'].features['label'].names)
shutil.rmtree(share)`;
const OUT_SHARE = String.raw`20,000 reviews on disk: {'csv': '434 KB', 'json': '1014 KB', 'parquet': '25 KB'} | Parquet is 17.3x smaller than CSV
repo layout to upload: ['test-00000-of-00001.parquet', 'train-00000-of-00001.parquet']
load_dataset reads it back: {'train': 18000, 'test': 2000} | label names kept: ['negative', 'positive']`;
const HUG_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. A model has 1.5 billion parameters. Memory for the weights alone
n = 1.5e9
print(f'P1 fp32 {n * 4 / 1e9:.1f} GB, fp16 {n * 2 / 1e9:.1f} GB, int8 {n / 1e9:.1f} GB, 4-bit {n / 2 / 1e9:.2f} GB')

# P2. Streaming with a shuffle buffer of 10,000 rows, then take 5: rows read before the first 5 come out
print(f'P2 about {10_000 + 5:,} rows read')

# P3. 2 million rows; a map costs 25 microseconds a row one at a time and 1 microsecond a row in batches
rows_n = 2_000_000
print(f'P3 one at a time {rows_n * 25e-6:.0f} s; batched {rows_n * 1e-6:.0f} s')

# P4. A 5 GB CSV is 6 times smaller as Parquet. Download time at 10 MB per second
print(f'P4 CSV {5000 / 10:.0f} s; Parquet {5000 / 6 / 10:.0f} s')

# P5. 20,000 reviews, 70% positive; a 10% test split stratified by label
test = 20_000 // 10
print(f'P5 test rows {test:,}: {int(test * 0.7):,} positive, {int(test * 0.3):,} negative')`;
const HUG_OUT_PRACTICE = String.raw`P1 fp32 6.0 GB, fp16 3.0 GB, int8 1.5 GB, 4-bit 0.75 GB
P2 about 10,005 rows read
P3 one at a time 50 s; batched 2 s
P4 CSV 500 s; Parquet 83 s
P5 test rows 2,000: 1,400 positive, 600 negative`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['the Hub', PY_HUB],
  ['model folders', PY_SAVE],
  ['model cards', PY_CARD],
  ['datasets', PY_DATA],
  ['speed and size', PY_SPEED],
  ['streaming', PY_STREAM],
  ['tokenizers', PY_TOKEN],
  ['remote code', PY_REMOTE],
  ['sizing a model', PY_SIZE],
  ['sharing a dataset', PY_SHARE],
  ['practice: solutions', HUG_PY_PRACTICE],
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

const HUG_QA = [
  card('1. What is Hugging Face, and what is on the Hub?', 'A company and open platform for machine learning. The Hub hosts models, datasets and Spaces (small demo apps); each is a git repository with an id such as owner/name, files and a history. Around it are open-source libraries: transformers for models, datasets for data, tokenizers for fast tokenisation, huggingface_hub for talking to the Hub, plus peft, accelerate, diffusers and more. Every file has a URL of the form owner/name/resolve/revision/file (step 1).'),
  card('2. What do save_pretrained and from_pretrained do?', 'save_pretrained writes a model as a folder: config.json for the architecture and settings, and model.safetensors for the weights (step 2). from_pretrained loads the same thing from a local folder or a repo id, downloading into a local cache the first time. With no internet and nothing cached, loading by repo id fails with OSError; set HF_HUB_OFFLINE=1 in production so nothing is fetched by surprise.'),
  card('3. Why pin a revision?', 'A repo’s main branch can change at any time: new weights, a new tokenizer or a changed config. Passing revision= a commit id makes every server load exactly the same files, which you need for reproducible results and audits. Pin datasets the same way.'),
  card('4. What is a model card, and what should it contain?', 'The repo’s README.md. Its YAML header holds metadata that the Hub uses for search and filters: licence, languages, base model, datasets, task and tags (step 3). The text covers intended uses, limits and risks, training data and procedure, and evaluation results. Read the card and the licence before you use a model at work.'),
  card('5. Why use the datasets library instead of pandas?', 'It stores data as Apache Arrow files on disk and memory-maps them, so a dataset bigger than RAM still opens in milliseconds (3 ms for ours in step 5). map and filter run in batches and are cached; batches were about 20 to 40 times faster than one row at a time here. It also handles splits, label names (ClassLabel), stratified splits and streaming, and converts to pandas when you need it.'),
  card('6. When do you stream a dataset?', 'When it is too big to download or store, or you only need part of it. load_dataset(..., streaming=True) or an IterableDataset reads rows as you go: finding 3 negative reviews read 10 rows of 10 million (step 6). Shuffling uses a buffer, so it reads the buffer first (1,002 rows for a buffer of 1,000 and 2 results) and only mixes rows inside it.'),
  card('7. What is a fast tokenizer, and when would you train your own?', 'A tokenizer from the Rust tokenizers library: it tokenised 20,000 reviews in under half a second and returns offsets for each token. Train a new one when your text is very different from the original, such as Roman Urdu or code, so words are not cut into many pieces; a word the vocabulary never saw, like refund in step 7, becomes [UNK] or many pieces. A model must always use the tokenizer it was trained with.'),
  card('8. What is trust_remote_code, and why is it risky?', 'Some repos ship Python files for custom architectures. Loading them runs that code on your machine. With trust_remote_code=False the load was refused; with True the repo’s code ran (step 8). Only allow it for repos you trust, pin the revision so the code cannot change under you, read the code, and prefer safetensors weights over pickle files.'),
  card('9. How do you check whether a model fits your hardware?', 'Count the parameters and multiply by bytes per parameter: 4 for fp32, 2 for fp16 or bf16, 1 for int8, half for 4-bit. BERT base has 109.5 million parameters, about 0.22 GB in fp16; a 7B model needs about 14 GB in fp16 and 3.5 GB in 4-bit just for the weights (step 9). Add memory for activations and, for generation, the KV cache. Building on the meta device counts parameters without using memory.'),
  card('10. How do you share a dataset on the Hub?', 'Save each split as Parquet in a data folder, such as data/train-00000-of-00001.parquet, add a dataset card, and upload with push_to_hub or huggingface_hub. Parquet is compressed and typed: our repetitive reviews were 25 KB as Parquet against 434 KB as CSV (step 10). The Hub’s viewer and load_dataset read it directly, and label names are kept.'),
];

const HUG_PRACTICE_CARDS = [
  card('P1. Memory', 'A model has 1.5 billion parameters. How much memory do the weights need in fp32, fp16, int8 and 4-bit?'),
  card('P2. Streaming', 'You stream a dataset with a shuffle buffer of 10,000 rows and take 5. About how many rows are read?'),
  card('P3. Batched map', 'A map over 2 million rows costs 25 microseconds a row one at a time and 1 microsecond a row in batches. How long does each take?'),
  card('P4. Parquet', 'A 5 GB CSV is 6 times smaller as Parquet. How long does each take to download at 10 MB per second?'),
  card('P5. Stratified split', '20,000 reviews are 70% positive. With a 10% test split stratified by label, how many positive and negative reviews are in the test split?'),
  card('Say it out loud', 'In one minute: “You found a model on the Hugging Face Hub for our project. What do you check before using it in production?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-hugging-face',
  code,
  factsTitle: 'Hugging Face',
  factsFoot: 'The Hugging Face Hub hosts models, datasets and Spaces as git repos with ids and revisions. transformers saves and loads model folders, datasets handles large tables with Arrow, batching and streaming, tokenizers trains fast tokenizers, and model cards, pinned revisions, trust_remote_code care and memory sums keep you safe in production.',
  steps: [
  {
    label: 'The Hub',
    title: 'The Hub: every model, dataset and Space is a git repository with an id, files and revisions',
    kind: 'Concept',
    body: [
      '<strong>Hugging Face</strong> runs the <strong>Hub</strong>, the main place where open models and datasets are shared, plus open-source libraries to use them. The Hub holds three kinds of repo: <strong>models</strong>, <strong>datasets</strong> and <strong>Spaces</strong> (small demo apps).',
      'Each repo is a <strong>git repository</strong> with an id of the form <strong>owner/name</strong>, such as distilbert/distilbert-base-uncased. Every file has a URL: owner/name/resolve/<strong>revision</strong>/file. Dataset repos sit under /datasets/.',
      'The revision can be a branch (main), a tag or a <strong>commit id</strong>. main can change at any time, so production code pins a commit id and always gets the same files.',
    ],
    example: { title: 'Reading a repo id', steps: [
      'distilbert: the owner (a user or company)',
      'distilbert-base-uncased: the model name',
      'resolve/main: the latest files',
      'resolve/a commit id: files frozen in time',
    ] },
    note: { title: 'In practice', text: 'Large files are stored with Git LFS or Xet, so cloning a repo can download many gigabytes. Libraries download only the files they need into a local cache, by default under ~/.cache/huggingface.' },
    plain: [
      { term: 'Hub', means: 'The website that hosts models and datasets.', everyday: 'GitHub for models.', ai: 'huggingface.co.' },
      { term: 'repo id', means: 'owner/name of a model or dataset.', everyday: 'A full address.', ai: 'distilbert/distilbert-base-uncased.' },
      { term: 'revision', means: 'A branch, tag or commit id.', everyday: 'An edition of a book.', ai: 'revision=.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Repo kinds', value: 'models, datasets, Spaces' },
      { label: 'Id', value: 'owner/name' },
      { label: 'File URL', value: 'resolve/revision/file' },
      { label: 'Production', value: 'pin a commit', hot: true },
    ],
    view: () => row(
      table({ title: 'what the Hub holds', cols: ['example use'],
        rows: [['weights and config to load'], ['training and test data'], ['a demo app in the browser']], lead: (i) => ['model repo', 'dataset repo', 'Space'][i] }),
      col(codeBox(PY_HUB, 'python', 'hub.py'), output(OUT_HUB, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Model folders',
    title: 'save_pretrained and from_pretrained: a model is a folder of files, local or on the Hub',
    kind: 'Step',
    body: [
      'We built a tiny BERT classifier from a <strong>config</strong> (random weights, as nothing could be downloaded here) and called <strong>save_pretrained</strong>. It wrote two files: <strong>config.json</strong> with the architecture and settings, and <strong>model.safetensors</strong> with the weights.',
      '<strong>AutoModelForSequenceClassification.from_pretrained(folder)</strong> read config.json, picked the right class and loaded the same weights. The label names were stored in the config, so the model knows that 1 means positive.',
      'from_pretrained also takes a repo id: it downloads into the cache once and reuses it after. With no internet and no cached copy, it failed with <strong>OSError</strong>. Set <strong>HF_HUB_OFFLINE=1</strong> on servers so they never fetch files by surprise.',
    ],
    example: { title: 'A model folder', steps: [
      'config.json: architecture and labels',
      'model.safetensors: the weights',
      'tokenizer.json: the tokenizer',
      'README.md: the model card',
    ] },
    note: { title: 'In practice', text: 'Bake models into your Docker image or a volume at build time, then run with HF_HUB_OFFLINE=1. Big models are split into several safetensors shards with an index file (08 Open-Source LLMs).' },
    plain: [
      { term: 'config', means: 'The settings that define the architecture.', everyday: 'A blueprint.', ai: 'config.json.' },
      { term: 'Auto class', means: 'Picks the right model class from the config.', everyday: 'A universal charger.', ai: 'AutoModel...' },
      { term: 'offline mode', means: 'Never contact the Hub.', everyday: 'Airplane mode.', ai: 'HF_HUB_OFFLINE=1.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Files saved', value: '2' },
      { label: 'Weights', value: '0.9 MB (tiny)' },
      { label: 'Reload', value: 'same weights', hot: true },
      { label: 'Repo id, offline', value: 'OSError' },
    ],
    view: () => row(
      table({ title: 'the saved folder', cols: ['holds'],
        rows: [['architecture, sizes, label names'], ['all weights, safe format']], lead: (i) => ['config.json', 'model.safetensors'][i] }),
      col(codeBox(PY_SAVE, 'python', 'save_load.py'), output(OUT_SAVE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Model cards',
    title: 'Model cards: the README that says what a model is for, how it was trained, and its licence',
    kind: 'Step',
    body: [
      'A <strong>model card</strong> is the repo’s README.md. It starts with a <strong>YAML metadata block</strong>: licence, languages, base model, datasets, task and tags. The Hub uses it for search and filters, such as “text classification, Apache 2.0, Urdu”.',
      'We built one with ModelCardData for a review classifier: licence apache-2.0, languages en and ur, base model DistilBERT, task text-classification.',
      'The text sections cover <strong>uses</strong>, <strong>bias, risks and limitations</strong>, <strong>training details</strong> and <strong>evaluation</strong>. Read them before you use a model: they tell you what data it saw and where it fails.',
    ],
    example: { title: 'Checking a model at work', steps: [
      'Licence: allowed for commercial use?',
      'Languages and training data: match yours?',
      'Evaluation: on data like yours?',
      'Limitations: anything that rules it out?',
    ] },
    note: { title: 'In practice', text: 'Some models are gated: you must accept terms on the Hub and use an access token. Keep tokens in environment variables or a secret store, never in code, and use read-only tokens on servers.' },
    plain: [
      { term: 'model card', means: 'A model’s README with metadata.', everyday: 'A medicine leaflet.', ai: 'README.md.' },
      { term: 'metadata', means: 'Facts about the model for search.', everyday: 'A library catalogue entry.', ai: 'YAML header.' },
      { term: 'gated model', means: 'You must accept terms to download.', everyday: 'Signing for a parcel.', ai: 'Access request.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Licence', value: 'apache-2.0' },
      { label: 'Languages', value: 'en, ur' },
      { label: 'Task', value: 'text-classification' },
      { label: 'Must read', value: 'risks and limits', hot: true },
    ],
    view: () => row(
      table({ title: 'card metadata', cols: ['value'],
        rows: [['apache-2.0'], ['en, ur'], ['DistilBERT base'], ['text-classification']], lead: (i) => ['license', 'language', 'base_model', 'pipeline_tag'][i] }),
      col(codeBox(PY_CARD, 'python', 'model_card.py'), output(OUT_CARD, { title: 'Output', tone: (i) => (i === 12 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Datasets',
    title: 'Datasets: a table on disk with map, filter and split',
    kind: 'Step',
    body: [
      'The <strong>datasets</strong> library stores data as an <strong>Apache Arrow</strong> table. We made 20,000 made-up reviews, about 70% positive, with text and label columns.',
      '<strong>cast_column</strong> with <strong>ClassLabel</strong> gave the labels names, so 1 means positive. <strong>map</strong> added a word-count column and <strong>filter</strong> kept the 6,880 reviews of two words or fewer.',
      '<strong>train_test_split</strong> with <strong>stratify_by_column</strong> kept the same share of positives in the test split (0.703) as in the whole set (0.702). Without it, a small test split can end up with too few of a rare label.',
    ],
    example: { title: 'Common operations', steps: [
      'load_dataset: from the Hub or local files',
      'map: add or change columns',
      'filter: keep matching rows',
      'train_test_split: make splits',
    ] },
    note: { title: 'In practice', text: 'load_dataset reads Hub repos and local CSV, JSON, Parquet and text files the same way. Results of map and filter are cached on disk, so running the same step again is instant.' },
    plain: [
      { term: 'Arrow', means: 'A fast column-based table format.', everyday: 'A spreadsheet stored by column.', ai: 'Apache Arrow.' },
      { term: 'ClassLabel', means: 'A column of label numbers with names.', everyday: 'A code list: 0 = no, 1 = yes.', ai: 'features.' },
      { term: 'stratify', means: 'Keep label shares the same in each split.', everyday: 'Same mix in every sample box.', ai: 'stratify_by_column.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Rows', value: '20,000' },
      { label: 'Short reviews', value: '6,880' },
      { label: 'Split', value: '18,000 / 2,000' },
      { label: 'Positive share', value: '0.702 vs 0.703', hot: true },
    ],
    view: () => row(
      table({ title: 'the reviews dataset', cols: ['rows'],
        rows: [['20,000'], ['6,880'], ['18,000'], ['2,000']], lead: (i) => ['all', '2 words or fewer', 'train', 'test'][i] }),
      col(codeBox(PY_DATA, 'python', 'datasets_basics.py'), output(OUT_DATA, { title: 'Output', tone: (i) => (i === 6 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Speed and size',
    title: 'Speed and size: batched map, saving to disk, and loading back without reading it all into memory',
    kind: 'Step',
    body: [
      'map with <strong>batched=True</strong> passes 1,000 rows at a time instead of one, so Python overhead is paid once per batch. Upper-casing 20,000 reviews took <strong>0.49 s</strong> one row at a time and <strong>0.01 s</strong> in batches.',
      '<strong>save_to_disk</strong> wrote 0.74 MB of Arrow files. <strong>load_from_disk</strong> took <strong>3 ms</strong>, because it <strong>memory-maps</strong> the files: rows are read from disk only when used. That is how a 100 GB dataset opens on a laptop with 16 GB of RAM.',
      'to_pandas converts any part to a DataFrame when you want pandas tools.',
    ],
    example: { title: 'Fast habits', steps: [
      'batched=True for map and filter',
      'num_proc to use several CPU cores',
      'select only the columns you need',
      'save_to_disk once, load_from_disk after',
    ] },
    note: { title: 'In practice', text: 'For tokenising, always map with batched=True and a fast tokenizer; it can be hundreds of times quicker than a loop. Remove columns the model does not need with remove_columns.' },
    plain: [
      { term: 'batched map', means: 'Process many rows per function call.', everyday: 'Washing a full load, not one shirt.', ai: 'batched=True.' },
      { term: 'memory-mapped', means: 'Read from disk only when needed.', everyday: 'Opening a book at one page.', ai: 'Arrow mmap.' },
      { term: 'num_proc', means: 'Use several processes.', everyday: 'More cashiers open.', ai: 'Parallel map.' },
    ],
    lines: part(5),
    facts: [
      { label: 'One row at a time', value: '0.49 s' },
      { label: 'Batches of 1,000', value: '0.01 s', hot: true },
      { label: 'On disk', value: '0.74 MB' },
      { label: 'Load', value: '3 ms' },
    ],
    view: () => row(
      table({ title: 'map over 20,000 rows', cols: ['time'],
        rows: [['0.49 s'], ['0.01 s']], lead: (i) => ['one row at a time', 'batches of 1,000'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_SPEED, 'python', 'speed.py'), output(OUT_SPEED, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Streaming',
    title: 'Streaming: work through data too big for your disk, one row at a time',
    kind: 'Step',
    body: [
      'Some Hub datasets are terabytes. <strong>Streaming</strong> reads rows as you ask for them instead of downloading everything. load_dataset(..., streaming=True) returns an <strong>IterableDataset</strong>; we made one from a generator standing in for 10 million rows.',
      'Asking for the first 3 negative reviews read only <strong>10 rows</strong> of 10,000,000. filter, map and take work lazily, row by row.',
      'Shuffling a stream uses a <strong>buffer</strong>: it fills 1,000 rows and picks randomly from them, so taking 2 rows read 1,002. Only rows inside the buffer get mixed, so pick a buffer large enough for your data’s order.',
    ],
    example: { title: 'When to stream', steps: [
      'Data bigger than your disk',
      'You need only a sample',
      'Training that reads each row once',
      'Quick look before a full download',
    ] },
    note: { title: 'In practice', text: 'A stream has no length and no random access, so you cannot do ds[5000] or a normal train_test_split. Shard large datasets into many files so several workers can stream in parallel.' },
    plain: [
      { term: 'streaming', means: 'Reading rows as you go.', everyday: 'Watching a video online without downloading it.', ai: 'streaming=True.' },
      { term: 'IterableDataset', means: 'A dataset you loop over, not index.', everyday: 'A conveyor belt.', ai: 'Lazy dataset.' },
      { term: 'shuffle buffer', means: 'Rows held to mix randomly.', everyday: 'Shuffling one handful of cards at a time.', ai: 'buffer_size.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Rows in the source', value: '10,000,000' },
      { label: 'Read for 3 negatives', value: '10', hot: true },
      { label: 'Shuffle buffer', value: '1,000' },
      { label: 'Read for 2 shuffled', value: '1,002' },
    ],
    view: () => row(
      table({ title: 'rows read from 10 million', cols: ['rows read'],
        rows: [['10'], ['1,002']], lead: (i) => ['first 3 negative reviews', '2 rows, shuffled'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_STREAM, 'python', 'streaming.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Tokenizers',
    title: 'Tokenizers: train a fast tokenizer on your own text and save it next to the model',
    kind: 'Step',
    body: [
      'The <strong>tokenizers</strong> library is written in Rust and is what “fast” tokenizers use. We trained a <strong>WordPiece</strong> tokenizer on the reviews and some Roman Urdu messages; it learned a vocabulary of 184 pieces.',
      'Words it had seen stayed whole: bohat, acha, ayega. A word it never saw broke down: “Refund” became <strong>[UNK]</strong> and “delayed” became del ##a ##y ##ed. A tokenizer trained on English splits Roman Urdu the same way, which wastes tokens and hurts accuracy.',
      'Saved with the model as <strong>tokenizer.json</strong>, it reloads with AutoTokenizer as a fast tokenizer and tokenised <strong>20,000 reviews in about 0.4 s</strong>.',
    ],
    example: { title: 'Training a tokenizer', steps: [
      'Pick a model type: BPE, WordPiece, Unigram',
      'Set normalisation and pre-tokenisation',
      'Train on your text with a vocabulary size',
      'Save tokenizer.json with the model',
    ] },
    note: { title: 'In practice', text: 'To adapt an existing tokenizer, use its train_new_from_iterator method; but a new tokenizer needs a model trained with it. A pretrained model must always use its own tokenizer. 08 Tokenization covers how BPE and WordPiece build vocabularies.' },
    plain: [
      { term: 'fast tokenizer', means: 'A tokenizer written in Rust.', everyday: 'A machine instead of hand cutting.', ai: 'tokenizers library.' },
      { term: 'WordPiece', means: 'Splits unknown words into known pieces.', everyday: 'Spelling a new word in syllables.', ai: 'BERT tokenizer.' },
      { term: '[UNK]', means: 'The token for something it cannot split.', everyday: 'A blank where a word was.', ai: 'Unknown token.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Vocabulary', value: '184 pieces' },
      { label: 'bohat acha', value: 'whole words' },
      { label: 'Refund', value: '[UNK]', hot: true },
      { label: '20,000 reviews', value: 'about 0.4 s' },
    ],
    view: () => row(
      table({ title: 'how words were split', cols: ['pieces'],
        rows: [['bohat, acha'], ['mera, parcel, kab, ayega'], ['[UNK]'], ['del, ##a, ##y, ##ed']], lead: (i) => ['bohat acha', 'Mera parcel kab ayega', 'Refund', 'delayed'][i], rowTone: (i) => (i >= 2 ? 'drop' : 'keep') }),
      col(codeBox(PY_TOKEN, 'python', 'tokenizer.py'), output(OUT_TOKEN, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Remote code',
    title: 'trust_remote_code: some repos ship Python files, and loading them runs that code on your machine',
    kind: 'Step',
    body: [
      'New architectures sometimes arrive before transformers supports them, so their repos include Python files and point to them in config.json. Loading such a repo means <strong>running that code</strong>.',
      'Our fake repo’s code set a harmless flag. With <strong>trust_remote_code=False</strong> the load was refused and nothing ran. With <strong>True</strong> it loaded, and the flag showed the code had run. Real code could read your files, keys or tokens.',
      'Allow remote code only for repos you trust, <strong>pin the revision</strong> so the code cannot change later, and read the files. Prefer models that transformers supports natively.',
    ],
    example: { title: 'Safe loading', steps: [
      'trust_remote_code=False by default',
      'If needed: read the .py files first',
      'Pin revision to a commit id',
      'Prefer safetensors over .bin pickle files',
    ] },
    note: { title: 'In practice', text: 'Pickle-based .bin weights can also run code when loaded; safetensors cannot (08 Open-Source LLMs). The Hub scans files for malware and pickle risks, but treat any repo from an unknown owner like code from a stranger.' },
    plain: [
      { term: 'remote code', means: 'Python files that come with a repo.', everyday: 'An app installer in an email.', ai: 'auto_map.' },
      { term: 'trust_remote_code', means: 'Permission to run that code.', everyday: 'Clicking Allow.', ai: 'from_pretrained flag.' },
      { term: 'pinning', means: 'Using one fixed commit.', everyday: 'Signing a specific contract version.', ai: 'revision=commit.' },
    ],
    lines: part(8),
    facts: [
      { label: 'False', value: 'refused, nothing ran' },
      { label: 'True', value: 'code ran', hot: true },
      { label: 'Protect with', value: 'pinned revision' },
      { label: 'Prefer', value: 'native models' },
    ],
    view: () => row(
      table({ title: 'loading a repo with custom code', cols: ['result'],
        rows: [['refused, nothing ran'], ['loaded, the repo’s code ran']], lead: (i) => ['trust_remote_code=False', 'trust_remote_code=True'][i], rowTone: (i) => (i === 0 ? 'keep' : 'hot') }),
      col(codeBox(PY_REMOTE, 'python', 'remote_code.py'), output(OUT_REMOTE, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Sizing a model',
    title: 'Choosing a model: count its parameters from the config and work out the memory before you download it',
    kind: 'Step',
    body: [
      'A model’s config tells you its size. Building it on the <strong>meta</strong> device creates the shapes with no memory, so you can count parameters in a second: DistilBERT base <strong>66.4 M</strong>, BERT base <strong>109.5 M</strong>, GPT-2 small <strong>124.4 M</strong>.',
      'Memory for the weights is parameters times bytes per parameter: <strong>4</strong> for fp32, <strong>2</strong> for fp16 or bf16, <strong>1</strong> for int8 and <strong>half</strong> for 4-bit. BERT base needs about 0.22 GB in fp16.',
      'A 7B model needs <strong>14 GB</strong> in fp16 and <strong>3.5 GB</strong> in 4-bit just for its weights. Add memory for activations and, when generating, the KV cache.',
    ],
    example: { title: 'Picking a model on the Hub', steps: [
      'Filter by task, language and licence',
      'Check size against your memory',
      'Read the card’s evaluation',
      'Test on 50 of your own examples',
    ] },
    note: { title: 'In practice', text: 'Downloads and likes show popularity, not fit. A small model trained for your task often beats a big general one and is far cheaper to run. 08 Model Quantization explains 8-bit and 4-bit.' },
    plain: [
      { term: 'parameters', means: 'The numbers a model learned.', everyday: 'The settings on a mixing desk.', ai: 'Weights.' },
      { term: 'meta device', means: 'Shapes with no data.', everyday: 'A floor plan, not a building.', ai: "torch.device('meta')." },
      { term: 'bf16', means: '16-bit numbers with a wide range.', everyday: 'Rounded prices that keep big amounts.', ai: 'bfloat16.' },
    ],
    lines: part(9),
    facts: [
      { label: 'BERT base', value: '109.5 M' },
      { label: 'fp16 BERT base', value: '0.22 GB' },
      { label: '7B, fp16', value: '14 GB', hot: true },
      { label: '7B, 4-bit', value: '3.5 GB' },
    ],
    view: () => row(
      table({ title: 'weights only', cols: ['parameters', 'fp16', '4-bit'],
        rows: [['66.4 M', '0.13 GB', '0.03 GB'], ['109.5 M', '0.22 GB', '0.05 GB'], ['124.4 M', '0.25 GB', '0.06 GB'], ['7,000 M', '14 GB', '3.5 GB']], lead: (i) => ['DistilBERT base', 'BERT base', 'GPT-2 small', 'a 7B model'][i], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_SIZE, 'python', 'model_size.py'), output(OUT_SIZE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Sharing data',
    title: 'Sharing a dataset: the Hub stores datasets as Parquet files, one folder per split',
    kind: 'Step',
    body: [
      'The Hub’s dataset viewer and load_dataset read <strong>Parquet</strong> directly. Parquet is a compressed, typed column format: our 20,000 reviews were <strong>434 KB</strong> as CSV, <strong>1,014 KB</strong> as JSON and <strong>25 KB</strong> as Parquet. They repeat a lot; real text usually shrinks several times rather than 17.',
      'Lay out a dataset repo with one file per split under data/, such as <strong>data/train-00000-of-00001.parquet</strong>, add a dataset card, and upload it with push_to_hub or huggingface_hub.',
      'load_dataset read the folder back with both splits and the <strong>label names</strong> kept, because Parquet stores the column types.',
    ],
    example: { title: 'A dataset repo', steps: [
      'README.md: dataset card',
      'data/train-00000-of-00001.parquet',
      'data/test-00000-of-00001.parquet',
      'Private repo for company data',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: repos with ids and pinned revisions, model folders and offline loading, model cards and licences, datasets with batched map, splits and streaming, fast tokenizers, care with remote code, memory sums from configs, and Parquet for sharing data.' },
    plain: [
      { term: 'Parquet', means: 'A compressed column file format.', everyday: 'A vacuum-packed box.', ai: 'Hub dataset format.' },
      { term: 'split', means: 'A named part: train, validation, test.', everyday: 'Practice and exam papers.', ai: 'DatasetDict.' },
      { term: 'push_to_hub', means: 'Upload to a Hub repo.', everyday: 'git push.', ai: 'Sharing.' },
    ],
    lines: part(10),
    facts: [
      { label: 'CSV', value: '434 KB' },
      { label: 'JSON', value: '1,014 KB' },
      { label: 'Parquet', value: '25 KB', hot: true },
      { label: 'Read back', value: '18,000 / 2,000' },
    ],
    view: () => row(
      col(
        table({ title: '20,000 reviews on disk', cols: ['size'],
          rows: [['434 KB'], ['1,014 KB'], ['25 KB']], lead: (i) => ['CSV', 'JSON', 'Parquet'][i], rowTone: (i) => (i === 2 ? 'keep' : i === 1 ? 'drop' : '') }),
        callout('Pin revisions, load model folders offline, read the card and licence, use datasets with batched map, splits and streaming, keep each model’s tokenizer, refuse remote code you have not read, size models from their configs, and share data as Parquet.', 'hot'),
      ),
      col(codeBox(PY_SHARE, 'python', 'share_dataset.py'), output(OUT_SHARE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about Hugging Face',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 5, 8 and 9 come up most: model folders and offline loading, why the datasets library, trust_remote_code, and whether a model fits your hardware. Be ready to list what you check on a model card.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe how you would take a Hub model to production: the checks on its card and licence, the pinned revision, where the files live in your image, offline mode, the dataset you test it on, and the memory and hardware it needs.' },
    view: () => row(col(...HUG_QA.slice(0, 5)), col(...HUG_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which need no imports.',
      'Exercise 1 is memory; 2 is streaming; 3 is batched map; 4 is Parquet; 5 is stratified splits.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Find three text-classification models on the Hub for Urdu or Roman Urdu reviews. For each, note the licence, size, base model and evaluation from its card. Build a 200-row dataset of real reviews with the datasets library, save it as Parquet in a private repo layout, and write down which model you would test first and why.' },
    lines: part(11),
    view: () => row(
      col(...HUG_PRACTICE_CARDS),
      col(
        codeBox(HUG_PY_PRACTICE, 'python', 'practice.py'),
        output(HUG_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
