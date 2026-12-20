// 12 · Transformers (the Hugging Face library).
// Using the transformers library itself: Auto classes and heads, the steps
// from text to a label, batches with padding and attention masks, pipeline(),
// fine-tuning with Trainer, training a causal language model, generate() and
// GenerationConfig, the KV cache and streaming, chat templates, and LoRA with
// peft. The theory lives in 06 Transformers, 08 LLM Fundamentals, 08 Fine-Tuning
// and 09 Text Generation; this lesson is the library you use at work.
//
// Every output below was printed by Python 3.13 with transformers 5.27,
// peft 0.22, datasets 5.2, tokenizers 0.23 and PyTorch 2.15 on a CPU (run, not
// typed). The machine had no access to the Hugging Face Hub, so nothing was
// downloaded: tiny BERT and GPT-2 models were built from configs and trained
// on made-up shop reviews and orders. That data is easy, so accuracies reach
// 1.000; real data will not. Timings come from one run. Snippets share a session.//
// Added in December 2026 after a gap check: a toolkit step (beam search,
// repetition controls, hidden states as sentence vectors, loading in
// bfloat16) and practice 6 to 8. It ran after the other snippets in the same
// session with the same versions.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_AUTO = String.raw`import os, time, tempfile, random, warnings
os.environ['HF_HUB_OFFLINE'] = '1'                    # no internet here; models are built from configs with random weights
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'; os.environ['TRANSFORMERS_VERBOSITY'] = 'error'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
warnings.filterwarnings('ignore')
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from transformers import (PreTrainedTokenizerFast, BertConfig, AutoModel, AutoModelForSequenceClassification,
                          AutoModelForTokenClassification, AutoModelForMaskedLM)
torch.manual_seed(0); rng = random.Random(0)
good = ['great fabric', 'fast delivery', 'good stitching', 'bohat acha', 'value for money']
bad = ['parcel came late', 'torn on arrival', 'colour faded', 'wrong size sent', 'bilkul bekaar']
def review():
    y = rng.random() < 0.7
    return {'text': rng.choice(good if y else bad) + rng.choice(['', '!', ' thanks', ' again']), 'label': int(y)}
rows = [review() for _ in range(3_000)]                # made-up shop reviews, 70% positive
wp = Tokenizer(models.WordPiece(unk_token='[UNK]')); wp.normalizer = normalizers.BertNormalizer(lowercase=True)
wp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
wp.train_from_iterator([r['text'] for r in rows] * 3, trainers.WordPieceTrainer(vocab_size=200, show_progress=False,
                       special_tokens=['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']))
from tokenizers.processors import TemplateProcessing
wp.post_processor = TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
tok = PreTrainedTokenizerFast(tokenizer_object=wp, unk_token='[UNK]', pad_token='[PAD]', cls_token='[CLS]', sep_token='[SEP]', mask_token='[MASK]')

# 1. Auto classes: one config, one body, different heads on top
cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                 num_labels=2, id2label={0: 'negative', 1: 'positive'}, label2id={'negative': 0, 'positive': 1})
x = tok(['great fabric!'], return_tensors='pt')
for cls in (AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoModelForMaskedLM):
    m = cls.from_config(cfg).eval()
    out = m(**x)
    first = out.last_hidden_state if cls is AutoModel else out.logits
    print(f'{cls.__name__:35} -> {type(m).__name__:30} {sum(p.numel() for p in m.parameters()):,} params | output {tuple(first.shape)}')`;
const OUT_AUTO = String.raw`AutoModel                           -> BertModel                      113,280 params | output (1, 5, 64)
AutoModelForSequenceClassification  -> BertForSequenceClassification  113,410 params | output (1, 2)
AutoModelForTokenClassification     -> BertForTokenClassification     109,250 params | output (1, 5, 2)
AutoModelForMaskedLM                -> BertForMaskedLM                113,551 params | output (1, 5, 143)`;
const PY_HAND = String.raw`# 2. By hand: text -> token ids -> model -> logits -> probabilities -> label
model = AutoModelForSequenceClassification.from_config(cfg).eval()
enc = tok('Fast delivery, bohat acha!', return_tensors='pt')
print('keys:', list(enc.keys()))
print('input_ids:', enc['input_ids'][0].tolist(), '->', tok.convert_ids_to_tokens(enc['input_ids'][0]))
with torch.no_grad():                                  # no gradients needed to predict: faster, less memory
    out = model(**enc)
probs = out.logits.softmax(-1)[0]
print('logits:', [round(v, 3) for v in out.logits[0].tolist()], '| probabilities:', [round(v, 3) for v in probs.tolist()],
      '| label:', model.config.id2label[int(probs.argmax())], '(random weights, so a coin toss)')
out = model(**enc, labels=torch.tensor([1]))           # pass labels and the model returns the loss too
print(f'with labels: loss {out.loss.item():.3f} (cross-entropy) | model.training: {model.training}')`;
const OUT_HAND = String.raw`keys: ['input_ids', 'attention_mask']
input_ids: [2, 90, 93, 1, 85, 84, 5, 3] -> ['[CLS]', 'fast', 'delivery', '[UNK]', 'bohat', 'acha', '!', '[SEP]']
logits: [-0.028, 0.013] | probabilities: [0.49, 0.51] | label: positive (random weights, so a coin toss)
with labels: loss 0.673 (cross-entropy) | model.training: False`;
const PY_PAD = String.raw`# 3. Batches: padding, truncation and the attention mask
texts = ['great fabric', 'parcel came late thanks', 'value for money again!']
batch = tok(texts, padding=True, truncation=True, max_length=16, return_tensors='pt')
for i, t in enumerate(texts):
    print(f'{t!r:26} ids {batch["input_ids"][i].tolist()} mask {batch["attention_mask"][i].tolist()}')
with torch.no_grad():
    alone = model(**tok(texts[0], return_tensors='pt')).logits[0]
    in_batch = model(**batch).logits[0]
    no_mask = model(input_ids=batch['input_ids']).logits[0]
print(f'"great fabric" alone vs padded in a batch: difference {float((alone - in_batch).abs().max()):.1e} with the mask, '
      f'{float((alone - no_mask).abs().max()):.1e} without it')
from transformers import DataCollatorWithPadding
feats = [tok(r['text'], truncation=True) for r in rows[:2000]]
fixed = 2000 * 32
dynamic = sum(len(b['input_ids'][0]) * len(b['input_ids'])
              for b in (DataCollatorWithPadding(tok)(feats[i:i + 32]) for i in range(0, 2000, 32)))
print(f'2,000 reviews: padding to max_length=32 makes {fixed:,} tokens; padding each batch to its longest makes {dynamic:,} ({fixed / dynamic:.1f}x fewer)')`;
const OUT_PAD = String.raw`'great fabric'             ids [2, 69, 70, 3, 0, 0, 0] mask [1, 1, 1, 1, 0, 0, 0]
'parcel came late thanks'  ids [2, 142, 140, 141, 58, 3, 0] mask [1, 1, 1, 1, 1, 1, 0]
'value for money again!'   ids [2, 100, 94, 99, 54, 5, 3] mask [1, 1, 1, 1, 1, 1, 1]
"great fabric" alone vs padded in a batch: difference 7.5e-09 with the mask, 4.5e-04 without it
2,000 reviews: padding to max_length=32 makes 64,000 tokens; padding each batch to its longest makes 12,000 (5.3x fewer)`;
const PY_PIPE = String.raw`# 4. pipeline(): the same three steps, wrapped
from transformers import pipeline
clf = pipeline('text-classification', model=model, tokenizer=tok, device='cpu')
print('pipeline:', clf('Fast delivery, bohat acha!'))
print('by hand :', {'label': model.config.id2label[int(probs.argmax())], 'score': round(float(probs.max()), 4)})
print('all labels:', clf('Fast delivery, bohat acha!', top_k=None))
many = [r['text'] for r in rows[:2000]]
t = time.perf_counter(); clf(many, batch_size=1); one = time.perf_counter() - t
t = time.perf_counter(); clf(many, batch_size=64); b64 = time.perf_counter() - t
print(f'2,000 reviews: batch_size=1 {one:.2f} s, batch_size=64 {b64:.2f} s ({one / b64:.0f}x faster)')`;
const OUT_PIPE = String.raw`pipeline: [{'label': 'positive', 'score': 0.5101529955863953}]
by hand : {'label': 'positive', 'score': 0.5102}
all labels: [{'label': 'positive', 'score': 0.5101529955863953}, {'label': 'negative', 'score': 0.4898470342159271}]
2,000 reviews: batch_size=1 3.60 s, batch_size=64 0.28 s (13x faster)`;
const PY_TRAIN = String.raw`# 5. Trainer: fine-tune the classifier on labelled reviews
import numpy as np
from datasets import Dataset, disable_progress_bars
from transformers import Trainer, TrainingArguments, PrinterCallback
disable_progress_bars()
data = Dataset.from_list(rows).train_test_split(test_size=500, seed=0)
data = data.map(lambda b: tok(b['text'], truncation=True, max_length=32), batched=True, remove_columns=['text'])
def accuracy(pred):
    return {'accuracy': float((pred.predictions.argmax(-1) == pred.label_ids).mean())}
torch.manual_seed(0)
clf_model = AutoModelForSequenceClassification.from_config(cfg)
args = TrainingArguments(output_dir=tempfile.mkdtemp(), per_device_train_batch_size=32, per_device_eval_batch_size=128,
                         num_train_epochs=2, learning_rate=5e-4, eval_strategy='epoch', save_strategy='no',
                         logging_strategy='epoch', report_to='none', seed=0, disable_tqdm=True)
trainer = Trainer(model=clf_model, args=args, train_dataset=data['train'], eval_dataset=data['test'],
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=accuracy)
trainer.remove_callback(PrinterCallback)              # keep the log quiet; it is still in trainer.state.log_history
print(f'before training: accuracy {trainer.evaluate()["eval_accuracy"]:.3f}')
t = time.perf_counter(); trainer.train(); took = time.perf_counter() - t
for h in trainer.state.log_history:
    if 'eval_accuracy' in h:
        print(f'after epoch {h["epoch"]:.0f}: eval loss {h["eval_loss"]:.3f}, accuracy {h["eval_accuracy"]:.3f}')
print(f'{len(data["train"]):,} training reviews, 2 epochs, {took:.1f} s on CPU')`;
const OUT_TRAIN = String.raw`before training: accuracy 0.306
after epoch 1: eval loss 0.052, accuracy 1.000
after epoch 2: eval loss 0.019, accuracy 1.000
2,500 training reviews, 2 epochs, 1.8 s on CPU`;
const PY_CLM = String.raw`# 6. A causal language model: labels are the input ids, shifted inside the model
from transformers import GPT2Config, AutoModelForCausalLM, DataCollatorForLanguageModeling
lines = [f'order {rng.choice(["shirt", "kurta", "shawl"])} size {rng.choice(["small", "medium", "large"])} deliver {rng.choice(["monday", "friday"])}' for _ in range(3000)]
cw = Tokenizer(models.WordLevel(unk_token='<unk>')); cw.pre_tokenizer = pre_tokenizers.Whitespace()
cw.train_from_iterator(lines, trainers.WordLevelTrainer(special_tokens=['<unk>', '<pad>', '<eos>'], show_progress=False))
cw.post_processor = TemplateProcessing(single='$A <eos>', special_tokens=[('<eos>', cw.token_to_id('<eos>'))])
gtok = PreTrainedTokenizerFast(tokenizer_object=cw, unk_token='<unk>', pad_token='<pad>', eos_token='<eos>')
gcfg = GPT2Config(vocab_size=gtok.vocab_size, n_positions=32, n_embd=64, n_layer=2, n_head=2,
                  bos_token_id=gtok.eos_token_id, eos_token_id=gtok.eos_token_id, pad_token_id=gtok.pad_token_id)
torch.manual_seed(0)
lm = AutoModelForCausalLM.from_config(gcfg)
collate = DataCollatorForLanguageModeling(gtok, mlm=False)   # copies input_ids to labels, -100 on padding
lm_data = Dataset.from_dict({'text': lines}).map(lambda b: gtok(b['text']), batched=True, remove_columns=['text'])
sample = collate([lm_data[0], lm_data[1]])
print('labels for one line:', sample['labels'][0].tolist(), '(the same ids; the model shifts them by one)')
lm_args = TrainingArguments(output_dir=tempfile.mkdtemp(), per_device_train_batch_size=64, num_train_epochs=3, learning_rate=3e-3,
                            save_strategy='no', logging_strategy='no', report_to='none', seed=0, disable_tqdm=True)
before = lm(**collate([lm_data[i] for i in range(64)])).loss.item()
lm_trainer = Trainer(model=lm, args=lm_args, train_dataset=lm_data, data_collator=collate)
lm_trainer.remove_callback(PrinterCallback); lm_trainer.train()
lm.eval()
with torch.no_grad():
    after = lm(**collate([lm_data[i] for i in range(64)])).loss.item()
floor = (np.log(3) + np.log(3) + np.log(2)) / 6          # 3 items, 3 sizes, 2 days: the only real choices in 6 predictions
print(f'loss {before:.2f} -> {after:.2f} | a random guess over {gtok.vocab_size} words is {np.log(gtok.vocab_size):.2f}; the best possible here is {floor:.2f}')`;
const OUT_CLM = String.raw`labels for one line: [4, 8, 5, 9, 3, 7, 2] (the same ids; the model shifts them by one)
loss 2.71 -> 0.49 | a random guess over 14 words is 2.64; the best possible here is 0.48`;
const PY_GEN = String.raw`# 7. generate(): the decoding settings, as a GenerationConfig
from transformers import GenerationConfig
prompt = gtok('order kurta size', return_tensors='pt', add_special_tokens=False)
def show(ids):
    return gtok.decode(ids[prompt['input_ids'].shape[1]:], skip_special_tokens=True)
greedy = lm.generate(**prompt, max_new_tokens=8, do_sample=False)
print('greedy, twice:      ', [show(greedy[0]), show(lm.generate(**prompt, max_new_tokens=8, do_sample=False)[0])])
torch.manual_seed(1)
hot = lm.generate(**prompt, max_new_tokens=8, do_sample=True, temperature=1.0, top_p=0.95, num_return_sequences=3)
print('sampled, 3 answers: ', [show(s) for s in hot])
print('stopped at <eos>:   ', greedy.shape[1] - prompt['input_ids'].shape[1], 'new tokens of max 8')
gc = GenerationConfig(max_new_tokens=8, do_sample=False, eos_token_id=gtok.eos_token_id, pad_token_id=gtok.pad_token_id)
gc.save_pretrained(d := tempfile.mkdtemp())
print('saved', sorted(os.listdir(d)), '| model.generation_config is used when you pass no settings')`;
const OUT_GEN = String.raw`greedy, twice:       ['large deliver friday', 'large deliver friday']
sampled, 3 answers:  ['large deliver friday', 'medium deliver friday', 'medium deliver monday']
stopped at <eos>:    4 new tokens of max 8
saved ['generation_config.json'] | model.generation_config is used when you pass no settings`;
const PY_CACHE = String.raw`# 8. The KV cache, and streaming tokens as they are made
from transformers import TextIteratorStreamer
from threading import Thread
torch.manual_seed(0)
big = AutoModelForCausalLM.from_config(GPT2Config(vocab_size=500, n_positions=1024, n_embd=256, n_layer=6, n_head=8)).eval()
ids = torch.randint(0, 500, (1, 50))
for cache in (True, False):
    t = time.perf_counter()
    big.generate(ids, max_new_tokens=300, min_new_tokens=300, do_sample=False, use_cache=cache, pad_token_id=0)
    print(f'300 new tokens, use_cache={cache!s:5}: {time.perf_counter() - t:.2f} s')
streamer = TextIteratorStreamer(gtok, skip_prompt=True, skip_special_tokens=True)
Thread(target=lm.generate, kwargs=dict(**prompt, max_new_tokens=8, do_sample=False, streamer=streamer)).start()
print('streamed pieces:', [piece for piece in streamer if piece])`;
const OUT_CACHE = String.raw`300 new tokens, use_cache=True : 1.08 s
300 new tokens, use_cache=False: 4.23 s
streamed pieces: ['large', ' deliver', ' friday']`;
const PY_CHAT = String.raw`# 9. Chat templates: the tokenizer turns a list of messages into the exact text the model was trained on
gtok.chat_template = ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
                      "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
chat = [{'role': 'system', 'content': 'You answer shop questions in short sentences.'},
        {'role': 'user', 'content': 'Mera parcel kab ayega?'}]
text = gtok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
print(text, end='')
print('--- without add_generation_prompt the last line is missing:', repr(gtok.apply_chat_template(chat, tokenize=False)[-12:]))`;
const OUT_CHAT = String.raw`<|system|>
You answer shop questions in short sentences.<|end|>
<|user|>
Mera parcel kab ayega?<|end|>
<|assistant|>
--- without add_generation_prompt the last line is missing: 'ega?<|end|>\n'`;
const PY_LORA = String.raw`# 10. LoRA with peft: train small adapters beside frozen weights
from peft import LoraConfig, get_peft_model, PeftModel
torch.manual_seed(0)
base = AutoModelForSequenceClassification.from_config(cfg)
base_state = {k: v.clone() for k, v in base.state_dict().items()}
lora = get_peft_model(base, LoraConfig(task_type='SEQ_CLS', r=8, lora_alpha=16, lora_dropout=0.0, target_modules=['query', 'value']))
trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad); total = sum(p.numel() for p in lora.parameters())
print(f'trainable {trainable:,} of {total:,} ({100 * trainable / total:.1f}%) | LoRA on query and value, plus the new classifier head')
lora_args = TrainingArguments(output_dir=tempfile.mkdtemp(), per_device_train_batch_size=32, num_train_epochs=2, learning_rate=2e-3,
                              eval_strategy='no', save_strategy='no', logging_strategy='no', report_to='none', seed=0, disable_tqdm=True)
lt = Trainer(model=lora, args=lora_args, train_dataset=data['train'], eval_dataset=data['test'],
             data_collator=DataCollatorWithPadding(tok), compute_metrics=accuracy)
lt.remove_callback(PrinterCallback); lt.train()
frozen = torch.equal(lora.base_model.model.bert.embeddings.word_embeddings.weight, base_state['bert.embeddings.word_embeddings.weight'])
print(f'accuracy with LoRA: {lt.evaluate()["eval_accuracy"]:.3f} | original weights unchanged: {frozen}')
lora.eval()
lora.save_pretrained(ad := tempfile.mkdtemp())
full = tempfile.mkdtemp(); clf_model.save_pretrained(full)
size = lambda d: sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e3
print('adapter folder:', sorted(os.listdir(ad)), f'{size(ad):.0f} KB | full model {size(full):.0f} KB')
merged = lora.merge_and_unload()
with torch.no_grad():
    same = torch.allclose(merged(**batch).logits, lora(**batch).logits, atol=1e-5)
print('merge_and_unload ->', type(merged).__name__, '| same predictions:', same)`;
const OUT_LORA = String.raw`trainable 4,226 of 117,636 (3.6%) | LoRA on query and value, plus the new classifier head
accuracy with LoRA: 1.000 | original weights unchanged: True
adapter folder: ['README.md', 'adapter_config.json', 'adapter_model.safetensors'] 24 KB | full model 459 KB
merge_and_unload -> BertForSequenceClassification | same predictions: True`;
const TRF_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).
import math

# P1. LoRA with rank 16 on the query and value matrices (4,096 by 4,096) in all 32 layers of a 7B model
per_matrix = 4096 * 16 + 16 * 4096
lora_params = per_matrix * 2 * 32
print(f'P1 {lora_params:,} trainable parameters, {100 * lora_params / 7e9:.2f}% of 7 billion')

# P2. A batch of 4 reviews with 5, 9, 12 and 30 tokens: padding to max_length=128 against padding to the longest
lengths = [5, 9, 12, 30]
print(f'P2 max_length=128: {len(lengths) * 128} tokens; dynamic: {len(lengths) * max(lengths)} tokens')

# P3. A 100-token prompt and 200 new tokens: positions the model processes without and with a KV cache
prompt, new = 100, 200
without = sum(prompt + i for i in range(new))
print(f'P3 without a cache {without:,} positions; with a cache {prompt + new} ({without / (prompt + new):.0f}x fewer)')

# P4. 25,600 examples, batch size 16, gradient accumulation 4, 3 epochs: optimizer steps
steps = 25_600 // 16 // 4 * 3
print(f'P4 {steps:,} optimizer steps (each sees 64 examples)')

# P5. Cross-entropy loss when the model gives the right label 0.8, then 0.1
print(f'P5 p=0.8 loss {-math.log(0.8):.3f}; p=0.1 loss {-math.log(0.1):.3f}')

# P6. greedy vs beam search with 4 beams, 20 new tokens: sequences pushed through the model
print("P6 greedy %d, beam %d sequence-steps (4x the work)" % (20, 4 * 20))

# P7. weights of a 7B model in float32, bfloat16, int8 and 4-bit, in GB
print("P7", ", ".join("%s %.1f GB" % (n, 7e9 * b / 1e9) for n, b in [("fp32", 4), ("bf16", 2), ("int8", 1), ("4-bit", 0.5)]))

# P8. mean pooling with a mask: token vectors [1, 2], [3, 4] and a pad [9, 9], mask [1, 1, 0]
toks, mask = [[1, 2], [3, 4], [9, 9]], [1, 1, 0]
print("P8", [sum(v[d] * m for v, m in zip(toks, mask)) / sum(mask) for d in range(2)])`;
const TRF_OUT_PRACTICE = String.raw`P1 8,388,608 trainable parameters, 0.12% of 7 billion
P2 max_length=128: 512 tokens; dynamic: 120 tokens
P3 without a cache 39,900 positions; with a cache 300 (133x fewer)
P4 1,200 optimizer steps (each sees 64 examples)
P5 p=0.8 loss 0.223; p=0.1 loss 2.303
P6 greedy 20, beam 80 sequence-steps (4x the work)
P7 fp32 28.0 GB, bf16 14.0 GB, int8 7.0 GB, 4-bit 3.5 GB
P8 [2.0, 3.0]`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_DECODE = String.raw`beams = lm.generate(**prompt, max_new_tokens=8, num_beams=4, num_return_sequences=2, do_sample=False)
print('beam search, top 2: ', [show(b) for b in beams])
loop = lm.generate(**prompt, max_new_tokens=12, do_sample=False, min_new_tokens=12)
fixed = lm.generate(**prompt, max_new_tokens=12, do_sample=False, min_new_tokens=12, no_repeat_ngram_size=2, repetition_penalty=1.3)
print('forced to 12 tokens:', show(loop[0]))
print('no repeated pairs:  ', show(fixed[0]))
enc = tok(['great fabric, fast delivery', 'lovely fabric and quick delivery', 'parcel arrived torn'], padding=True, return_tensors='pt')
with torch.no_grad():
    out = clf_model(**enc, output_hidden_states=True)
print('hidden states:', len(out.hidden_states), 'tensors of', tuple(out.hidden_states[-1].shape), '(embeddings + one per layer)')
m = enc['attention_mask'].unsqueeze(-1)
vec = (out.hidden_states[-1] * m).sum(1) / m.sum(1)          # mean over real tokens only
vec = torch.nn.functional.normalize(vec, dim=1)
print('cosine 0-1 %.3f, 0-2 %.3f' % ((vec[0] @ vec[1]).item(), (vec[0] @ vec[2]).item()))
big32 = AutoModelForCausalLM.from_config(GPT2Config(vocab_size=500, n_positions=1024, n_embd=256, n_layer=6, n_head=8))
big16 = AutoModelForCausalLM.from_config(GPT2Config(vocab_size=500, n_positions=1024, n_embd=256, n_layer=6, n_head=8), dtype=torch.bfloat16)
print('float32 %.1f MB, bfloat16 %.1f MB' % (big32.get_memory_footprint() / 1e6, big16.get_memory_footprint() / 1e6))`;
const OUT_DECODE = String.raw`beam search, top 2:  ['large deliver friday', 'large deliver monday']
forced to 12 tokens: large deliver friday size large deliver friday friday friday friday friday friday
no repeated pairs:   large deliver friday size small deliver monday friday friday monday monday size
hidden states: 3 tensors of (3, 13, 64) (embeddings + one per layer)
cosine 0-1 0.534, 0-2 -0.936
float32 20.5 MB, bfloat16 10.3 MB`;

const PARTS = [
  ['Auto classes', PY_AUTO],
  ['by hand', PY_HAND],
  ['padding and masks', PY_PAD],
  ['pipeline', PY_PIPE],
  ['Trainer', PY_TRAIN],
  ['causal LM', PY_CLM],
  ['generate', PY_GEN],
  ['KV cache and streaming', PY_CACHE],
  ['chat templates', PY_CHAT],
  ['LoRA with peft', PY_LORA],
  ['beam search, repetition, hidden states, bfloat16', PY_DECODE],
  ['practice: solutions', TRF_PY_PRACTICE],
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

const TRF_QA = [
  card('1. What are the Auto classes, and how is AutoModel different from AutoModelForSequenceClassification?', 'Auto classes read config.json and build the right architecture, so the same code loads BERT, RoBERTa or DistilBERT. AutoModel gives the body alone: one vector per token (last_hidden_state). The AutoModelFor... classes add a task head on the same body: sequence classification gives one score per label for the whole text, token classification one score per label per token, masked LM one score per vocabulary word per token, causal LM the next-token scores (step 1).'),
  card('2. Walk through what happens when you classify one sentence.', 'The tokenizer turns text into input_ids, adds special tokens such as [CLS] and [SEP], and builds an attention_mask. The model returns logits, one raw score per label. Softmax turns them into probabilities, argmax picks the label, and config.id2label names it (step 2). Use model.eval() and torch.no_grad() to predict. Pass labels and the model also returns the loss.'),
  card('3. What is the attention mask for?', 'In a batch, shorter texts are padded to the longest. The mask marks real tokens with 1 and padding with 0, so attention ignores the padding. With the mask, a sentence gave the same scores alone and in a padded batch (difference 7.5e-09); without it the scores changed (step 3). Decoder models that generate in batches pad on the left.'),
  card('4. What is dynamic padding, and why does it matter?', 'Padding each batch only to its own longest text, done by DataCollatorWithPadding, instead of padding everything to max_length. For 2,000 short reviews it made 12,000 tokens instead of 64,000, so 5.3 times less work (step 3). Sorting or grouping texts by length (group_by_length) saves even more.'),
  card('5. What does pipeline() do, and when would you not use it?', 'It wraps the tokenizer, the model and the post-processing (softmax, label names) for a task, and its answer matched the manual steps exactly (step 4). It is great for prototypes and batch jobs; set batch_size and device (batch_size=64 was 13 times faster than 1 here). For a production service you often call the tokenizer and model yourself, or use a serving engine, to control batching, timeouts and outputs.'),
  card('6. What do you need to fine-tune with Trainer?', 'A model, TrainingArguments (output folder, batch size, learning rate, epochs, evaluation and saving strategy, seed), a tokenised train and eval dataset, a data collator, and a compute_metrics function. Trainer runs the loop, mixed precision, gradient accumulation, evaluation, checkpoints and logging (step 5). Always measure the metric before training as a baseline: 0.306 here, then 1.000 on this easy made-up data.'),
  card('7. How is a causal language model trained in transformers?', 'The labels are the input ids themselves. DataCollatorForLanguageModeling with mlm=False copies input_ids into labels and sets padding to -100 so it is ignored; the model shifts labels by one so each position predicts the next token (step 6). The loss is cross-entropy; compare it with a random guess (the log of the vocabulary size) and with the best possible for the data.'),
  card('8. Which generate() settings do you use, and where do they live?', 'Greedy (do_sample=False) gives the same answer every time; sampling with temperature and top_p gives variety (step 7). max_new_tokens caps the length and eos_token_id stops early. num_return_sequences returns several answers. Settings can be saved as generation_config.json next to the model, and generate uses them when you pass none. 09 Text Generation covers beam search and the theory.'),
  card('9. What is the KV cache, and why is it on by default?', 'When generating, each new token needs the keys and values of all earlier tokens. The cache keeps them, so each step processes only the new token. Without it the whole sequence is run again each step: 300 new tokens took 4.23 s instead of 1.08 s on our small model (step 8), and the gap grows with length. It costs memory that grows with sequence length and batch size (08 Context Windows).'),
  card('10. What are chat templates, and what can go wrong?', 'Chat models are trained on text with special markers for each role. tokenizer.apply_chat_template turns a list of messages into that exact text, and add_generation_prompt=True adds the opening of the assistant’s turn so the model answers rather than continuing the user’s message (step 9). Using the wrong template, or none, quietly makes answers worse. LoRA with peft then lets you fine-tune such a model cheaply: 3.6% of the parameters trained, a 24 KB adapter, and merge_and_unload for serving (step 10).'),
  card('11. Beam search or sampling, and how do you stop repetition?', 'Beam search keeps the k best partial answers and suits short exact outputs; sampling with temperature and top_p reads more naturally for chat. When greedy text looped (“friday friday friday”), no_repeat_ngram_size=2 and repetition_penalty=1.3 broke the loop (step 11).'),
  card('12. How do you get a sentence vector from a transformer?', 'Ask for output_hidden_states, take the last layer, and average over real tokens using the attention mask (or use the [CLS] vector, or a model trained for embeddings). Two happy reviews scored cosine 0.534 and a complaint −0.936 (step 11, practice 8).'),
];

const TRF_PRACTICE_CARDS = [
  card('P1. LoRA size', 'LoRA with rank 16 goes on the query and value matrices (4,096 by 4,096) in all 32 layers of a 7B model. How many trainable parameters is that, and what share of 7 billion?'),
  card('P2. Padding', 'A batch has 4 reviews of 5, 9, 12 and 30 tokens. How many tokens with padding to max_length=128, and with dynamic padding?'),
  card('P3. KV cache', 'A 100-token prompt, 200 new tokens. About how many token positions does the model process without a KV cache and with one?'),
  card('P4. Trainer steps', '25,600 examples, batch size 16, gradient accumulation 4, 3 epochs. How many optimizer steps?'),
  card('P5. Loss', 'What is the cross-entropy loss when the model gives the right label a probability of 0.8? And 0.1?'),
  card('P6. Beam cost', 'Greedy decoding versus beam search with 4 beams, for 20 new tokens: how many sequence-steps go through the model?'),
  card('P7. Memory by dtype', 'How many GB do the weights of a 7-billion-parameter model take in float32, bfloat16, int8 and 4-bit?'),
  card('P8. Masked mean', 'Token vectors [1, 2], [3, 4] and a padding token [9, 9] with mask [1, 1, 0]. What is the masked mean?'),
  card('Say it out loud', 'In one minute: “Walk me through fine-tuning a Hugging Face model to classify our customer reviews, from loading it to using it in our app.”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-transformers',
  code,
  factsTitle: 'Transformers library',
  factsFoot: 'The transformers library loads any architecture through Auto classes and task heads, turns text into ids and masks with a tokenizer, wraps both in pipeline(), fine-tunes with Trainer, generates with generate() and the KV cache, formats chats with chat templates, and works with peft for LoRA adapters.',
  steps: [
  {
    label: 'Auto classes',
    title: 'Auto classes: one config and one body, with a different head on top for each task',
    kind: 'Concept',
    body: [
      '<strong>transformers</strong> is Hugging Face’s library of model code: hundreds of architectures behind one API. <strong>Auto classes</strong> read config.json and build the right one, so the same code loads BERT, RoBERTa or DistilBERT.',
      'From one tiny BERT config we built four models. <strong>AutoModel</strong> is the body alone: one 64-number vector per token. The <strong>AutoModelFor...</strong> classes add a <strong>head</strong>: two scores for the whole text (sequence classification), two scores per token (token classification), or 143 scores per token, one per vocabulary word (masked LM).',
      'The body is the same in all four, so parameter counts differ only by the head. The token classifier is smaller because it drops BERT’s pooler layer.',
    ],
    example: { title: 'Pick the head for the task', steps: [
      'Sentiment or topic: ForSequenceClassification',
      'Names in text (NER): ForTokenClassification',
      'Chat and text generation: ForCausalLM',
      'Embeddings for search: AutoModel plus pooling',
    ] },
    note: { title: 'In practice', text: 'Loading a pretrained body into a classification class prints a warning that the head is newly initialised. That is expected: the head must be trained on your labels before its scores mean anything.' },
    plain: [
      { term: 'body', means: 'The transformer layers that make token vectors.', everyday: 'A car’s engine.', ai: 'BertModel.' },
      { term: 'head', means: 'A small layer that turns vectors into task scores.', everyday: 'The attachment on a drill.', ai: 'classifier.' },
      { term: 'logits', means: 'Raw scores before softmax.', everyday: 'Points before turning into percentages.', ai: 'out.logits.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Body output', value: '1 x 5 x 64' },
      { label: 'Classifier', value: '1 x 2' },
      { label: 'Token classifier', value: '1 x 5 x 2' },
      { label: 'Masked LM', value: '1 x 5 x 143', hot: true },
    ],
    view: () => row(
      table({ title: 'same body, different heads', cols: ['output shape'],
        rows: [['(1, 5, 64)'], ['(1, 2)'], ['(1, 5, 2)'], ['(1, 5, 143)']], lead: (i) => ['AutoModel', 'ForSequenceClassification', 'ForTokenClassification', 'ForMaskedLM'][i] }),
      col(codeBox(PY_AUTO, 'python', 'auto_classes.py'), output(OUT_AUTO, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'By hand',
    title: 'By hand: text to token ids, ids to logits, logits to probabilities and a label',
    kind: 'Step',
    body: [
      'The <strong>tokenizer</strong> returned input_ids and an attention_mask. It added <strong>[CLS]</strong> at the start and <strong>[SEP]</strong> at the end, and the comma became <strong>[UNK]</strong> because our tiny tokenizer never saw one.',
      'The model returned <strong>logits</strong> (−0.028 and 0.013). <strong>Softmax</strong> made them probabilities (0.49 and 0.51), <strong>argmax</strong> picked 1, and config.id2label named it positive. The weights are random, so this is a coin toss until we train.',
      'Predict inside <strong>torch.no_grad()</strong> with the model in <strong>eval()</strong> mode, which turns off dropout. Pass <strong>labels</strong> and the model also returns the <strong>loss</strong> (0.673), which is what training lowers.',
    ],
    example: { title: 'The four steps', steps: [
      'tokenizer(text, return_tensors=pt)',
      'model(**inputs).logits',
      'logits.softmax(-1)',
      'config.id2label[argmax]',
    ] },
    note: { title: 'In practice', text: 'Move inputs to the same device as the model, such as cuda, and load big models in bf16 with torch_dtype. A shape or device mismatch is the most common error you will see.' },
    plain: [
      { term: 'input_ids', means: 'The token numbers for the text.', everyday: 'Words turned into page numbers in a dictionary.', ai: 'Model input.' },
      { term: 'softmax', means: 'Turns scores into probabilities that sum to 1.', everyday: 'Shares of a pie.', ai: 'logits.softmax.' },
      { term: 'eval mode', means: 'Turns off training-only behaviour like dropout.', everyday: 'Exam mode, not practice mode.', ai: 'model.eval().' },
    ],
    lines: part(2),
    facts: [
      { label: 'Tokens', value: '8 with [CLS] and [SEP]' },
      { label: 'Probabilities', value: '0.49 / 0.51' },
      { label: 'Label', value: 'positive (a coin toss)' },
      { label: 'Loss with labels', value: '0.673', hot: true },
    ],
    view: () => row(
      table({ title: 'Fast delivery, bohat acha!', cols: ['value'],
        rows: [['8 tokens'], ['-0.028, 0.013'], ['0.49, 0.51'], ['positive']], lead: (i) => ['input_ids', 'logits', 'probabilities', 'label'][i] }),
      col(codeBox(PY_HAND, 'python', 'by_hand.py'), output(OUT_HAND, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Padding and masks',
    title: 'Batches: padding, truncation and the attention mask',
    kind: 'Step',
    body: [
      'A batch must be a rectangle, so <strong>padding=True</strong> adds [PAD] tokens (id 0) to shorter texts, and <strong>truncation</strong> with max_length cuts long ones. The <strong>attention mask</strong> marks real tokens 1 and padding 0.',
      '“great fabric” scored the same alone and padded in a batch: the difference was <strong>7.5e-09</strong> with the mask. Without the mask, attention looked at the padding and the scores changed by <strong>4.5e-04</strong>, on a random model; on a trained one it can flip answers.',
      '<strong>Dynamic padding</strong> pads each batch only to its own longest text. For 2,000 short reviews that made <strong>12,000 tokens instead of 64,000</strong> with max_length=32, so 5.3 times less work. DataCollatorWithPadding does it for you.',
    ],
    example: { title: 'Padding rules', steps: [
      'Always pass the attention mask',
      'Pad each batch, not the whole dataset',
      'Truncate to what the model was trained on',
      'Decoders generating in batches: pad on the left',
    ] },
    note: { title: 'In practice', text: 'group_by_length=True in TrainingArguments puts texts of similar length in the same batch, which cuts padding further. 09 Text Generation shows why batched generation needs left padding.' },
    plain: [
      { term: 'padding', means: 'Filler tokens that make a batch even.', everyday: 'Packing paper in a box.', ai: '[PAD].' },
      { term: 'attention mask', means: '1 for real tokens, 0 for padding.', everyday: 'Telling the reader to skip the blanks.', ai: 'attention_mask.' },
      { term: 'truncation', means: 'Cutting text longer than a limit.', everyday: 'A tweet limit.', ai: 'max_length.' },
    ],
    lines: part(3),
    facts: [
      { label: 'With mask', value: '7.5e-09 difference', hot: true },
      { label: 'Without mask', value: '4.5e-04' },
      { label: 'Pad to 32', value: '64,000 tokens' },
      { label: 'Dynamic', value: '12,000 tokens' },
    ],
    view: () => row(
      table({ title: 'one padded batch', cols: ['attention mask'],
        rows: [['1 1 1 1 0 0 0'], ['1 1 1 1 1 1 0'], ['1 1 1 1 1 1 1']], lead: (i) => ['great fabric', 'parcel came late thanks', 'value for money again!'][i] }),
      col(codeBox(PY_PAD, 'python', 'padding.py'), output(OUT_PAD, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'pipeline()',
    title: 'pipeline(): the same three steps, wrapped, with batching',
    kind: 'Step',
    body: [
      '<strong>pipeline</strong> wraps the tokenizer, the model and the post-processing for a task. Its answer for our sentence, positive at 0.5102, matched the manual steps exactly; <strong>top_k=None</strong> returns every label.',
      'Pipelines exist for many tasks: text-classification, token-classification (NER), question-answering, summarization, translation, text-generation, feature-extraction, zero-shot-classification, automatic-speech-recognition and more.',
      'Pass a list with <strong>batch_size</strong>: 2,000 reviews took <strong>3.60 s</strong> one at a time and <strong>0.28 s</strong> in batches of 64, about 13 times faster on CPU.',
    ],
    example: { title: 'pipeline arguments', steps: [
      'task: text-classification, ...',
      'model and tokenizer: object or repo id',
      'device: cpu, cuda or a GPU number',
      'batch_size: for lists of inputs',
    ] },
    note: { title: 'In practice', text: 'Pipelines are great for prototypes and batch jobs. For a live service, a serving engine such as vLLM or Text Generation Inference handles many users at once far better (next lessons).' },
    plain: [
      { term: 'pipeline', means: 'Tokenizer, model and post-processing in one call.', everyday: 'A ready meal.', ai: 'pipeline().' },
      { term: 'batch_size', means: 'How many inputs run together.', everyday: 'Seats on a bus.', ai: 'Throughput setting.' },
      { term: 'top_k=None', means: 'Return scores for all labels.', everyday: 'The full scoreboard.', ai: 'All classes.' },
    ],
    lines: part(4),
    facts: [
      { label: 'pipeline score', value: '0.5102' },
      { label: 'By hand', value: '0.5102', hot: true },
      { label: 'batch_size=1', value: '3.60 s' },
      { label: 'batch_size=64', value: '0.28 s' },
    ],
    view: () => row(
      table({ title: '2,000 reviews on CPU', cols: ['time'],
        rows: [['3.60 s'], ['0.28 s']], lead: (i) => ['batch_size=1', 'batch_size=64'][i], rowTone: (i) => (i === 1 ? 'keep' : 'drop') }),
      col(codeBox(PY_PIPE, 'python', 'pipeline.py'), output(OUT_PIPE, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Trainer',
    title: 'Trainer: fine-tune the classifier with a few objects instead of a hand-written loop',
    kind: 'Step',
    body: [
      'We tokenised the reviews with a batched map, split off 500 for evaluation, and gave <strong>Trainer</strong> the model, <strong>TrainingArguments</strong>, both datasets, a <strong>data collator</strong> for dynamic padding and a <strong>compute_metrics</strong> function.',
      'Before training, accuracy was <strong>0.306</strong>: the random head called everything negative. After one epoch it was <strong>1.000</strong> and the eval loss fell to 0.052. The made-up reviews are very easy; real reviews will score lower.',
      'Trainer runs the loop for you: batches, the optimizer and learning-rate schedule, evaluation, checkpoints, logging, mixed precision with bf16=True, gradient accumulation and several GPUs.',
    ],
    example: { title: 'TrainingArguments you will set', steps: [
      'learning_rate, num_train_epochs',
      'per_device_train_batch_size, gradient_accumulation_steps',
      'eval_strategy, save_strategy, load_best_model_at_end',
      'bf16, seed, report_to',
    ] },
    note: { title: 'In practice', text: 'Always evaluate before training, so you know the baseline. Keep a test set that you never tune on. 08 Fine-Tuning covers data quality, overfitting and early stopping.' },
    plain: [
      { term: 'Trainer', means: 'A ready-made training loop.', everyday: 'A personal trainer with a plan.', ai: 'transformers.Trainer.' },
      { term: 'data collator', means: 'Builds a batch from examples.', everyday: 'Packing orders into boxes.', ai: 'DataCollatorWithPadding.' },
      { term: 'compute_metrics', means: 'Your function for scores like accuracy.', everyday: 'The marking scheme.', ai: 'Evaluation hook.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Before', value: '0.306 accuracy' },
      { label: 'After epoch 1', value: '1.000', hot: true },
      { label: 'Training reviews', value: '2,500' },
      { label: 'Time', value: '1.8 s on CPU' },
    ],
    view: () => row(
      table({ title: 'accuracy on 500 held-out reviews', cols: ['accuracy', 'eval loss'],
        rows: [['0.306', 'n/a'], ['1.000', '0.052'], ['1.000', '0.019']], lead: (i) => ['before', 'epoch 1', 'epoch 2'][i], rowTone: (i) => (i === 0 ? 'drop' : 'keep') }),
      col(codeBox(PY_TRAIN, 'python', 'trainer.py'), output(OUT_TRAIN, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Causal LM',
    title: 'A causal language model: the labels are the input ids, and the model shifts them',
    kind: 'Step',
    body: [
      'To train a text generator, <strong>DataCollatorForLanguageModeling(mlm=False)</strong> copies input_ids into <strong>labels</strong> (padding becomes −100, which the loss ignores). Inside the model, the labels shift by one so each position predicts the next token.',
      'We trained a tiny GPT-2 on 3,000 made-up order lines such as “order kurta size large deliver friday”. The loss fell from <strong>2.71</strong>, a little worse than a random guess over 14 words (2.64), to <strong>0.49</strong>.',
      'The best possible loss here is <strong>0.48</strong>, because item, size and day are random choices no model can predict. Knowing the floor tells you when to stop.',
    ],
    example: { title: 'Two kinds of language model', steps: [
      'Masked LM (BERT): fill in hidden tokens',
      'Causal LM (GPT): predict the next token',
      'mlm=True or mlm=False in the collator',
      'For chat SFT, mask the prompt with -100',
    ] },
    note: { title: 'In practice', text: '08 LLM Fundamentals explains next-token loss and perplexity; 08 Fine-Tuning shows masking the prompt so only the answer is learned. Libraries such as TRL’s SFTTrainer handle that masking for chat data.' },
    plain: [
      { term: 'causal LM', means: 'A model that predicts the next token.', everyday: 'Autocomplete.', ai: 'AutoModelForCausalLM.' },
      { term: 'labels', means: 'The right answers for the loss.', everyday: 'The answer key.', ai: 'labels=input_ids.' },
      { term: '-100', means: 'A label value the loss skips.', everyday: 'A question that does not count.', ai: 'ignore_index.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Loss before', value: '2.71' },
      { label: 'Loss after', value: '0.49', hot: true },
      { label: 'Random guess', value: '2.64' },
      { label: 'Best possible', value: '0.48' },
    ],
    view: () => row(
      table({ title: 'training loss', cols: ['loss'],
        rows: [['2.71'], ['2.64'], ['0.49'], ['0.48']], lead: (i) => ['before training', 'random guess', 'after 3 epochs', 'best possible'][i], rowTone: (i) => (i === 2 ? 'keep' : '') }),
      col(codeBox(PY_CLM, 'python', 'causal_lm.py'), output(OUT_CLM, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : '') })),
    ),
  },
  {
    label: 'generate()',
    title: 'generate(): greedy or sampled, how long, and when to stop',
    kind: 'Step',
    body: [
      'With <strong>do_sample=False</strong> (greedy), generate picked the most likely token each time and gave “large deliver friday” both times. With <strong>do_sample=True</strong>, temperature and top_p, three answers came back different.',
      '<strong>max_new_tokens</strong> caps the length; the model stopped after <strong>4 tokens</strong> because it produced the end token (eos_token_id). <strong>num_return_sequences</strong> returns several answers.',
      'Settings can be saved as <strong>generation_config.json</strong> next to the model; generate uses them when you pass none, which is why the same model can behave differently in two codebases.',
    ],
    example: { title: 'Common settings', steps: [
      'Extraction or code: do_sample=False',
      'Chat: temperature 0.7, top_p 0.9',
      'Always set max_new_tokens',
      'Check eos_token_id and pad_token_id',
    ] },
    note: { title: 'In practice', text: 'Set a seed with torch.manual_seed when you need repeatable samples in tests. 09 Text Generation covers beam search, repetition and how temperature changes the output.' },
    plain: [
      { term: 'greedy', means: 'Always take the most likely token.', everyday: 'Always the safest move.', ai: 'do_sample=False.' },
      { term: 'top_p', means: 'Sample from the smallest set covering p of the probability.', everyday: 'Choosing among the likely options only.', ai: 'Nucleus sampling.' },
      { term: 'eos token', means: 'The token that means stop.', everyday: 'A full stop.', ai: 'eos_token_id.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Greedy twice', value: 'same answer' },
      { label: 'Sampled', value: '3 different', hot: true },
      { label: 'Stopped at eos', value: 'after 4 of 8' },
      { label: 'Saved as', value: 'generation_config.json' },
    ],
    view: () => row(
      table({ title: 'order kurta size ...', cols: ['continuation'],
        rows: [['large deliver friday'], ['large deliver friday'], ['medium deliver friday'], ['medium deliver monday']], lead: (i) => ['greedy', 'sample 1', 'sample 2', 'sample 3'][i] }),
      col(codeBox(PY_GEN, 'python', 'generate.py'), output(OUT_GEN, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'KV cache',
    title: 'The KV cache makes generation fast, and a streamer sends tokens as they come',
    kind: 'Step',
    body: [
      'Each new token attends to all earlier tokens. The <strong>KV cache</strong> keeps their keys and values, so each step runs only the new token. Without it, the whole sequence is run again every step.',
      'On a 6-layer model, 300 new tokens after a 50-token prompt took <strong>1.08 s</strong> with use_cache=True and <strong>4.23 s</strong> without. The gap grows with length. The cache costs memory that grows with sequence length and batch size.',
      'A <strong>TextIteratorStreamer</strong> lets generate run in a thread while your code reads pieces as they arrive (“large”, “ deliver”, “ friday”), so a user sees the answer start at once.',
    ],
    example: { title: 'What users feel', steps: [
      'Time to first token: the prompt',
      'Then one token per step',
      'Cache: each step stays cheap',
      'Streaming: text appears as it is made',
    ] },
    note: { title: 'In practice', text: 'use_cache is on by default; leave it on. In a web app, stream the pieces to the browser with server-sent events. 08 Context Windows covers KV-cache memory, GQA and sliding windows.' },
    plain: [
      { term: 'KV cache', means: 'Saved keys and values of earlier tokens.', everyday: 'Notes so you do not reread the book.', ai: 'past_key_values.' },
      { term: 'streamer', means: 'Hands out text while it is generated.', everyday: 'Live subtitles.', ai: 'TextIteratorStreamer.' },
      { term: 'time to first token', means: 'Wait before the first word appears.', everyday: 'Ringing before someone answers.', ai: 'TTFT.' },
    ],
    lines: part(8),
    facts: [
      { label: 'With cache', value: '1.08 s' },
      { label: 'Without', value: '4.23 s', hot: true },
      { label: 'New tokens', value: '300' },
      { label: 'Streamed pieces', value: '3' },
    ],
    view: () => row(
      table({ title: '300 new tokens, 6 layers, CPU', cols: ['time'],
        rows: [['1.08 s'], ['4.23 s']], lead: (i) => ['use_cache=True', 'use_cache=False'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_CACHE, 'python', 'kv_cache.py'), output(OUT_CACHE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Chat templates',
    title: 'Chat templates: turn a list of messages into the exact text the model was trained on',
    kind: 'Step',
    body: [
      'Chat models were trained on text with special markers for each role. Each model’s tokenizer carries its own <strong>chat template</strong>, a small Jinja program. We wrote one with markers like &lt;|user|&gt; and &lt;|end|&gt;.',
      '<strong>apply_chat_template(messages)</strong> turned a system and a user message into that text. <strong>add_generation_prompt=True</strong> added “&lt;|assistant|&gt;” at the end, so the model answers instead of continuing the user’s message. Without it the text ended after the user’s turn.',
      'Every model family uses different markers. Using the wrong template, or plain text, still runs but quietly makes answers worse.',
    ],
    example: { title: 'Using a chat model', steps: [
      'messages = list of role and content',
      'apply_chat_template(..., add_generation_prompt=True)',
      'generate, then decode only the new tokens',
      'Append the answer for the next turn',
    ] },
    note: { title: 'In practice', text: 'Use the template in the model’s own tokenizer_config.json, and the same one for fine-tuning and serving. Tool calls also go through the template, via the tools argument (11 Tool Calling).' },
    plain: [
      { term: 'chat template', means: 'Rules that turn messages into model text.', everyday: 'A form layout.', ai: 'tokenizer.chat_template.' },
      { term: 'generation prompt', means: 'The start of the assistant’s turn.', everyday: 'Handing someone the microphone.', ai: 'add_generation_prompt.' },
      { term: 'Jinja', means: 'A small template language.', everyday: 'Mail merge.', ai: 'Template engine.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Messages', value: 'system + user' },
      { label: 'Ends with', value: '<|assistant|>', hot: true },
      { label: 'Without the flag', value: 'ends at the user turn' },
      { label: 'Wrong template', value: 'quietly worse' },
    ],
    view: () => row(
      table({ title: 'messages to text', cols: ['becomes'],
        rows: [['<|system|> ... <|end|>'], ['<|user|> ... <|end|>'], ['<|assistant|>']], lead: (i) => ['system message', 'user message', 'generation prompt'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_CHAT, 'python', 'chat_template.py'), output(OUT_CHAT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : '') })),
    ),
  },
  {
    label: 'LoRA with peft',
    title: 'LoRA with peft: train small adapters beside frozen weights, then merge them for serving',
    kind: 'Step',
    body: [
      'The <strong>peft</strong> library adds LoRA to any transformers model. <strong>get_peft_model</strong> with a <strong>LoraConfig</strong> (rank 8 on the query and value layers) froze the original weights and left <strong>4,226 of 117,636</strong> parameters trainable, 3.6%: the adapters plus the new classifier head.',
      'The same Trainer trained it to <strong>1.000</strong> accuracy on the easy reviews, and the original weights were unchanged. save_pretrained wrote a <strong>24 KB</strong> adapter folder against 459 KB for the full model; on a 7B model that is megabytes against gigabytes.',
      '<strong>merge_and_unload</strong> folded the adapters into the weights and gave back a plain BertForSequenceClassification with the same predictions, so serving needs no peft.',
    ],
    example: { title: 'peft in four calls', steps: [
      'LoraConfig(r, lora_alpha, target_modules)',
      'get_peft_model(model, config)',
      'Trainer(...).train()',
      'save_pretrained, or merge_and_unload',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: Auto classes and heads, tokenizer then model then softmax, masks and dynamic padding, pipeline for quick work, Trainer with a baseline, labels for a causal LM, generate settings, the KV cache and streaming, the model’s own chat template, and LoRA adapters that merge for serving.' },
    plain: [
      { term: 'peft', means: 'Hugging Face’s library for parameter-efficient fine-tuning.', everyday: 'Add-ons instead of a new car.', ai: 'LoRA, prompt tuning.' },
      { term: 'adapter', means: 'Small trained weights added to a frozen model.', everyday: 'A plug adapter.', ai: 'adapter_model.safetensors.' },
      { term: 'merge', means: 'Fold the adapter into the base weights.', everyday: 'Sewing a patch in for good.', ai: 'merge_and_unload.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Trainable', value: '3.6%' },
      { label: 'Accuracy', value: '1.000' },
      { label: 'Adapter folder', value: '24 KB', hot: true },
      { label: 'Full model', value: '459 KB' },
    ],
    view: () => row(
      col(
        table({ title: 'full fine-tune against LoRA', cols: ['trainable', 'saved'],
          rows: [['113,410', '459 KB'], ['4,226', '24 KB']], lead: (i) => ['full model', 'LoRA rank 8'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
        callout('Load with Auto classes, always pass the attention mask, pad per batch, measure a baseline before Trainer, set generate settings on purpose, keep the KV cache on and stream, use the model’s own chat template, and fine-tune big models with LoRA adapters that you merge for serving.', 'hot'),
      ),
      col(codeBox(PY_LORA, 'python', 'lora_peft.py'), output(OUT_LORA, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Decoding & vectors',
    title: 'Beam search, repetition controls, hidden states and loading in bfloat16',
    kind: 'Toolkit',
    body: [
      '<code>num_beams=4</code> keeps the 4 best partial answers at each step instead of 1, and <code>num_return_sequences=2</code> returns the top 2: “large deliver friday” and “large deliver monday”. Beam search suits short, exact outputs such as translation or extraction; for chat, sampling reads more naturally (step 7).',
      'Forced to write 12 tokens, greedy decoding looped: “… friday friday friday friday”. <code>no_repeat_ngram_size=2</code> forbids repeating any pair of tokens and <code>repetition_penalty=1.3</code> lowers the score of tokens already used, so the text varied instead.',
      '<code>output_hidden_states=True</code> returns the vectors after every layer: 3 tensors of (3, 13, 64) for this 2-layer model. Averaging the last layer over the real tokens only (using the attention mask) gives one vector per text: the two happy reviews scored cosine 0.534, the torn parcel −0.936. Loading with <code>dtype=torch.bfloat16</code> halved memory from 20.5 MB to 10.3 MB; with real checkpoints, <code>device_map="auto"</code> spreads layers over the GPUs you have.',
    ],
    example: { title: 'Pick the setting', steps: [
      'Exact, short answers: num_beams 3 to 5.',
      'Loops or stutters: repetition_penalty 1.1 to 1.3, or no_repeat_ngram_size.',
      'Sentence vectors from any encoder: output_hidden_states + masked mean.',
      'Fit a bigger model: dtype bfloat16, then 8- or 4-bit (08 Model Quantization).',
    ] },
    note: { title: 'Watch out', text: 'Mean-pool with the attention mask, or the padding tokens pull every short text’s vector towards the same point. And a vector from a classifier is shaped by its labels; for search, use a model trained for embeddings (10 Embeddings).' },
    plain: [
      { term: 'beam search', means: 'Keep the k best partial answers at each step.', everyday: 'Following the 4 most promising routes at every junction.', ai: 'Translation, extraction.' },
      { term: 'repetition penalty', means: 'Lower the score of tokens already generated.', everyday: 'A rule against saying the same word twice.', ai: 'Stops loops.' },
      { term: 'hidden states', means: 'The vectors each layer produces for every token.', everyday: 'Drafts of an essay after each edit.', ai: 'Sentence embeddings.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Beam top 2', value: 'friday, monday' },
      { label: 'Greedy, 12 tokens', value: 'loops on friday', hot: true },
      { label: 'Hidden states', value: '3 × (3, 13, 64)' },
      { label: 'bfloat16', value: '20.5 → 10.3 MB' },
    ],
    view: () => row(
      table({ title: 'decoding settings', cols: ['what it does'], lead: (i) => ['num_beams', 'num_return_sequences', 'no_repeat_ngram_size', 'repetition_penalty', 'min_new_tokens'][i],
        rows: [['keep k best partial answers'], ['return several answers'], ['never repeat an n-gram'], ['penalise used tokens'], ['do not stop early']], rowTone: (i) => (i === 3 ? 'hot' : '') }),
      col(codeBox(PY_DECODE, 'python', 'decode_vectors.py'), output(OUT_DECODE, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : i === 5 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about the transformers library',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 3, 6 and 9 come up most: the steps from text to a label, the attention mask, fine-tuning with Trainer, and the KV cache. Be ready to sketch the tokenizer, model and softmax steps on a whiteboard.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe one model you fine-tuned or would fine-tune end to end: the head, the data and collator, the baseline and metric, the Trainer settings, LoRA or full fine-tuning, and how you served it with the right chat template and generate settings.' },
    view: () => row(col(...TRF_QA.slice(0, 6)), col(...TRF_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel), which need no imports.',
      'Exercise 1 is LoRA size; 2 is padding; 3 is the KV cache; 4 is Trainer steps; 5 is the loss; 6 is beam cost; 7 is memory by dtype; 8 is mean pooling.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Fine-tune a small pretrained model such as DistilBERT on 1,000 of your own labelled reviews or messages with Trainer. Record accuracy before and after, then repeat with LoRA through peft and compare accuracy, training time and the size of what you save. Write down which you would ship and why.' },
    lines: part(12),
    view: () => row(
      col(...TRF_PRACTICE_CARDS),
      col(
        codeBox(TRF_PY_PRACTICE, 'python', 'practice.py'),
        output(TRF_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
