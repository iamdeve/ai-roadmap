// 12 · LlamaIndex: connecting LLMs to your own data.
// Documents and nodes, an ingestion pipeline that skips unchanged files,
// vector indexes and retrievers, query engines and response modes, metadata
// filters and similarity cutoffs, loading folders and saving indexes,
// event-driven Workflows, agents with tools, retrieval evaluation, and
// structured extraction. Section 10 RAG Systems covers the ideas behind
// retrieval; this lesson shows how LlamaIndex provides them.
//
// Every output below was printed by Python 3.13 with llama-index-core
// 0.14.26 (run, not typed). The LlamaIndex code is real; small classes
// stand in for the embedding model (hashed words) and the LLMs (they pick
// a matching sentence or follow a script), so answers come from simple
// rules, not a real model. The shop data is made up. Snippets share a
// session.//
// Added in December 2026 after a gap check: a toolkit step (as_chat_engine,
// ChatMemoryBuffer, chat modes) and practice 6 to 8. It ran after the other
// snippets in the same session, with its own stand-in chat LLM.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_NODES = String.raw`import hashlib, math, random, time, os, shutil
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.embeddings import BaseEmbedding
# 1. Documents become nodes: chunks that keep their metadata and links to their neighbours
docs = [
  Document(text='Delivery. Orders inside Punjab arrive in 2 to 3 days. Orders to Sindh, KPK and Balochistan take 4 to 6 days. '
                'We ship with TCS and Leopards. You get a tracking number by SMS as soon as the parcel leaves our Lahore warehouse. '
                'Orders placed after 4 pm are packed the next working day. Delivery is free on orders above 5,000 rupees.', metadata={'file': 'delivery.txt', 'category': 'delivery'}, doc_id='delivery'),
  Document(text='Returns. You can return unworn clothes within 7 days of delivery. Food items cannot be returned. '
                'Refunds reach your bank account in 5 working days. '
                'To start a return, send your order number and a photo of the item on WhatsApp. We arrange the pickup from your door.', metadata={'file': 'returns.txt', 'category': 'returns'}, doc_id='returns'),
  Document(text='Payment. We accept cash on delivery, bank transfer and JazzCash. Cash on delivery has a 150 rupee fee. '
                'Bank transfers must be made within 24 hours of ordering. '
                'Send the transfer receipt on WhatsApp so we can confirm the order. Orders without payment are cancelled after 24 hours.', metadata={'file': 'payment.txt', 'category': 'payment'}, doc_id='payment'),
]
splitter = SentenceSplitter(chunk_size=60, chunk_overlap=0)
nodes = splitter.get_nodes_from_documents(docs)
print(f'{len(docs)} documents -> {len(nodes)} nodes')
n = nodes[1]
print('node 2 text:', n.text)
print('node 2 metadata:', n.metadata)
names = {x.node_id: f'node {i + 1}' for i, x in enumerate(nodes)}
print('node 2 links:', {k.name: names.get(v.node_id, 'document ' + v.node_id) for k, v in n.relationships.items()})`;
const OUT_NODES = String.raw`3 documents -> 6 nodes
node 2 text: You get a tracking number by SMS as soon as the parcel leaves our Lahore warehouse. Orders placed after 4 pm are packed the next working day. Delivery is free on orders above 5,000 rupees.
node 2 metadata: {'file': 'delivery.txt', 'category': 'delivery'}
node 2 links: {'SOURCE': 'document delivery', 'PREVIOUS': 'node 1'}`;
const PY_INGEST = String.raw`# 2. An ingestion pipeline: split and embed once, and skip documents that have not changed
from llama_index.core.ingestion import IngestionPipeline, DocstoreStrategy
from llama_index.core.storage.docstore import SimpleDocumentStore
embed_calls = []
STOP = set('the and you your what for are can with our how does there this that from has have get any will made'.split())
class WordHashEmbedding(BaseEmbedding):            # a tiny stand-in embedding model: hashed words, so shared words mean similar vectors
    def _vec(self, text):
        v = [0.0] * 128
        for w in text.lower().replace('.', ' ').replace(',', ' ').replace('?', ' ').split():
            if len(w) > 2 and w not in STOP: v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1; return [x / n for x in v]
    def _get_text_embedding(self, text): embed_calls.append(1); return self._vec(text)
    def _get_query_embedding(self, query): return self._vec(query)
    async def _aget_query_embedding(self, query): return self._vec(query)
Settings.embed_model = WordHashEmbedding()
pipeline = IngestionPipeline(transformations=[splitter, Settings.embed_model], docstore=SimpleDocumentStore(),
                            docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY)   # skip documents whose hash is unchanged
first = pipeline.run(documents=docs)
print(f'run 1: {len(first)} nodes, {len(embed_calls)} embedding calls, vector length {len(first[0].embedding)}')
embed_calls.clear()
second = pipeline.run(documents=docs)
print(f'run 2, nothing changed: {len(second)} nodes, {len(embed_calls)} embedding calls')
changed = [docs[0], docs[1], Document(text=docs[2].text.replace('150 rupee', '200 rupee'), metadata=docs[2].metadata, doc_id='payment')]
embed_calls.clear()
third = pipeline.run(documents=changed)
print(f'run 3, payment.txt edited: {len(third)} nodes re-embedded, {len(embed_calls)} embedding calls')`;
const OUT_INGEST = String.raw`run 1: 6 nodes, 6 embedding calls, vector length 128
run 2, nothing changed: 0 nodes, 0 embedding calls
run 3, payment.txt edited: 2 nodes re-embedded, 2 embedding calls`;
const PY_RETRIEVE = String.raw`# 3. An index and a retriever: find the nodes closest to a question
index = VectorStoreIndex(first)                            # nodes already carry embeddings from the pipeline
retriever = index.as_retriever(similarity_top_k=2)
for q in ('How long does delivery to Sindh take?', 'Can I return food items?', 'Is there a fee for cash on delivery?'):
    hits = retriever.retrieve(q)
    print(f'{q!r:42} ->', [(h.node.metadata['file'], round(h.score, 2)) for h in hits])`;
const OUT_RETRIEVE = String.raw`'How long does delivery to Sindh take?'    -> [('delivery.txt', 0.5), ('delivery.txt', 0.32)]
'Can I return food items?'                 -> [('returns.txt', 0.31), ('returns.txt', 0.14)]
'Is there a fee for cash on delivery?'     -> [('payment.txt', 0.55), ('delivery.txt', 0.48)]`;
const PY_QUERY = String.raw`# 4. A query engine: retrieve, then have the LLM write an answer from the nodes; response modes change how many calls that takes
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
llm_calls = []
class ExtractiveLLM(CustomLLM):                    # a stand-in LLM: answers with the context sentence that shares most words with the question
    @property
    def metadata(self): return LLMMetadata(context_window=4096, num_output=128, model_name='stand-in')
    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw):
        llm_calls.append(len(prompt))
        query = prompt.split('Query: ')[-1].split('\n')[0] if 'Query: ' in prompt else prompt.split('\n')[-1]
        qw = {w.strip('?.,').lower() for w in query.split() if len(w) > 3}
        body = prompt.split('Query: ')[0].replace('\n', ' ')
        sents = [x.strip() + '.' for x in body.split('. ') if 'context' not in x.lower() and len(x.split()) > 3]
        return CompletionResponse(text=max(sents, key=lambda x: len(qw & {w.strip('?.,').lower() for w in x.split()})))
    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw): yield self.complete(prompt)
Settings.llm = ExtractiveLLM()
engine = index.as_query_engine(similarity_top_k=2)
answer = engine.query('How many days does delivery to Sindh take?')
print('answer:', answer.response)
print('sources:', [s.node.metadata['file'] for s in answer.source_nodes])
for mode in ('compact', 'refine', 'tree_summarize'):
    llm_calls.clear()
    index.as_query_engine(similarity_top_k=4, response_mode=mode).query('How do refunds work?')
    print(f'{mode:15}: {len(llm_calls)} LLM call{'s' * (len(llm_calls) != 1)} for 4 nodes, {sum(llm_calls):,} prompt characters')`;
const OUT_QUERY = String.raw`answer: Orders to Sindh, KPK and Balochistan take 4 to 6 days.
sources: ['delivery.txt', 'returns.txt']
compact        : 1 LLM call for 4 nodes, 901 prompt characters
refine         : 4 LLM calls for 4 nodes, 2,698 prompt characters
tree_summarize : 1 LLM call for 4 nodes, 937 prompt characters`;
const PY_FILTER = String.raw`# 5. Narrow the search: filter by metadata before ranking, and drop weak matches after
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.postprocessor import SimilarityPostprocessor
q = 'How long until I get my money back?'
print('no filter:        ', [(h.node.metadata['file'], round(h.score, 2)) for h in index.as_retriever(similarity_top_k=3).retrieve(q)])
only_returns = MetadataFilters(filters=[ExactMatchFilter(key='category', value='returns')])
print('category=returns: ', [(h.node.metadata['file'], round(h.score, 2)) for h in index.as_retriever(similarity_top_k=3, filters=only_returns).retrieve(q)])
cutoff = SimilarityPostprocessor(similarity_cutoff=0.2)
for q2 in ('Is delivery free on big orders?', 'Do you deliver to Gilgit?', 'What is the weather today?'):
    raw = index.as_retriever(similarity_top_k=3).retrieve(q2)
    kept = cutoff.postprocess_nodes(raw)
    print(f'{q2!r:34} scores {[round(h.score, 2) for h in raw]} -> kept {len(kept)} above 0.2')`;
const OUT_FILTER = String.raw`no filter:         [('returns.txt', 0.12), ('payment.txt', 0.1), ('delivery.txt', 0.08)]
category=returns:  [('returns.txt', 0.12), ('returns.txt', 0.0)]
'Is delivery free on big orders?'  scores [0.5, 0.47, 0.16] -> kept 2 above 0.2
'Do you deliver to Gilgit?'        scores [0.11, 0.0, 0.0] -> kept 0 above 0.2
'What is the weather today?'       scores [0.0, 0.0, 0.0] -> kept 0 above 0.2`;
const PY_STORE = String.raw`# 6. Load a folder of files, save the index to disk, and load it again without re-embedding
import tempfile
from llama_index.core import SimpleDirectoryReader, StorageContext, load_index_from_storage
folder = tempfile.mkdtemp()
for d in docs: open(os.path.join(folder, d.metadata['file']), 'w').write(d.text)
loaded = SimpleDirectoryReader(folder).load_data()
print('read', len(loaded), 'files; metadata kept for each:', sorted(k for k in loaded[0].metadata if k in ('file_name', 'file_size', 'file_type', 'last_modified_date')))
embed_calls.clear()
disk_index = VectorStoreIndex.from_documents(loaded, transformations=[SentenceSplitter(chunk_size=128, chunk_overlap=0)])   # file metadata counts toward chunk size, so allow more room
print('built:', len(embed_calls), 'embedding calls')
store = os.path.join(folder, 'storage')
disk_index.storage_context.persist(persist_dir=store)
print('saved files:', sorted(os.listdir(store)))
embed_calls.clear()
reloaded = load_index_from_storage(StorageContext.from_defaults(persist_dir=store))
print('reloaded:', len(embed_calls), 'embedding calls | same top hit:',
      reloaded.as_retriever(similarity_top_k=1).retrieve('fee for cash on delivery')[0].node.text == disk_index.as_retriever(similarity_top_k=1).retrieve('fee for cash on delivery')[0].node.text)
shutil.rmtree(folder)`;
const OUT_STORE = String.raw`read 3 files; metadata kept for each: ['file_name', 'file_size', 'file_type', 'last_modified_date']
built: 3 embedding calls
saved files: ['default__vector_store.json', 'docstore.json', 'graph_store.json', 'image__vector_store.json', 'index_store.json']
reloaded: 0 embedding calls | same top hit: True`;
const PY_FLOW = String.raw`# 7. Workflows: steps that react to events, so you can branch, loop and run things in parallel
import asyncio
from llama_index.core.workflow import Workflow, step, StartEvent, StopEvent, Event
from llama_index.core import get_response_synthesizer
class Retrieved(Event):
    question: str
    nodes: list
class ShopAnswers(Workflow):
    @step
    async def retrieve(self, ev: StartEvent) -> Retrieved | StopEvent:
        nodes = cutoff.postprocess_nodes(index.as_retriever(similarity_top_k=2).retrieve(ev.question))
        if not nodes: return StopEvent(result='I could not find that in our policies; a person will reply soon.')
        return Retrieved(question=ev.question, nodes=nodes)
    @step
    async def answer(self, ev: Retrieved) -> StopEvent:
        reply = get_response_synthesizer().synthesize(ev.question, ev.nodes)
        return StopEvent(result=f'{reply} (from {ev.nodes[0].node.metadata["file"]})')
flow = ShopAnswers(timeout=10)
async def ask(q): return await flow.run(question=q)
for q in ('Is delivery free on big orders?', 'Do you deliver to Gilgit?'):
    print(f'{q!r:34} ->', asyncio.run(ask(q)))
class Lost(Event):
    pass
class Broken(Workflow):
    @step
    async def start(self, ev: StartEvent) -> Lost: return Lost()
async def run_broken(): return await Broken(timeout=5).run()
try: asyncio.run(run_broken())
except Exception as e: print('a workflow with no way to finish ->', type(e).__name__, '|', str(e))`;
const OUT_FLOW = String.raw`'Is delivery free on big orders?'  -> Delivery is free on orders above 5,000 rupees. (from delivery.txt)
'Do you deliver to Gilgit?'        -> I could not find that in our policies; a person will reply soon.
a workflow with no way to finish -> WorkflowConfigurationError | At least one Event of type StopEvent must be returned by any step. (Workflow 'Broken' has no @step that returns StopEvent.)`;
const PY_AGENT = String.raw`# 8. An agent: tools from functions and from the query engine, chosen by the LLM in a loop
from llama_index.core.tools import FunctionTool, QueryEngineTool
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.llms import ChatResponse, ChatMessage
def order_status(order_id: str) -> str:
    """Look up the delivery status of an order by its id."""
    return {'A17': 'shipped on Dec 16 with TCS'}.get(order_id, 'no such order')
tools = [FunctionTool.from_defaults(order_status),
         QueryEngineTool.from_defaults(index.as_query_engine(similarity_top_k=1), name='shop_policy', description='Answers questions about delivery, returns and payment.')]
print('order_status as the LLM sees it:', tools[0].metadata.description.replace('\n', ' | '))
react_script = iter(['Thought: I need the order status.\nAction: order_status\nAction Input: {"order_id": "A17"}',
                     'Thought: Now the delivery time to Sindh.\nAction: shop_policy\nAction Input: {"input": "How long does delivery to Sindh take?"}',
                     'Thought: I can answer.\nAnswer: Order A17 shipped on Dec 16 with TCS; delivery to Sindh takes 4 to 6 days.'])
class ScriptedReActLLM(CustomLLM):                 # a stand-in LLM that writes ReAct steps from a script
    @property
    def metadata(self): return LLMMetadata(context_window=8192, num_output=256, model_name='stand-in', is_chat_model=False)
    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw): return CompletionResponse(text=next(react_script))
    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw): yield self.complete(prompt)
agent = ReActAgent(tools=tools, llm=ScriptedReActLLM())
async def run_agent():
    handler = agent.run('Where is order A17, and how long does delivery to Sindh take?')
    calls = []
    async for ev in handler.stream_events():
        if type(ev).__name__ == 'ToolCallResult': calls.append((ev.tool_name, str(ev.tool_output)))
    return calls, await handler
calls, result = asyncio.run(run_agent())
for name, out in calls: print(f'tool {name:13} ->', out)
print('answer:', result.response.content)`;
const OUT_AGENT = String.raw`order_status as the LLM sees it: order_status(order_id: str) -> str | Look up the delivery status of an order by its id.
tool order_status  -> shipped on Dec 16 with TCS
tool shop_policy   -> Orders to Sindh, KPK and Balochistan take 4 to 6 days.
answer: Order A17 shipped on Dec 16 with TCS; delivery to Sindh takes 4 to 6 days.`;
const PY_EVAL = String.raw`# 9. Measure retrieval: hit rate and MRR over questions whose right node you know
from llama_index.core.evaluation import RetrieverEvaluator
by_file = {}
for nd in first: by_file.setdefault(nd.metadata['file'], []).append(nd.node_id)
labelled = [('How long does delivery to Sindh take?', 'delivery.txt', 0), ('When do orders get packed?', 'delivery.txt', 1),
            ('Can I return food items?', 'returns.txt', 0), ('How do I start a return?', 'returns.txt', 1),
            ('Which payment methods do you accept?', 'payment.txt', 0), ('What happens if I do not pay?', 'payment.txt', 1),
            ('How long until I get my money back?', 'returns.txt', 0), ('Who delivers my parcel?', 'delivery.txt', 0)]
for k in (1, 3):
    ev = RetrieverEvaluator.from_metric_names(['hit_rate', 'mrr'], retriever=index.as_retriever(similarity_top_k=k))
    res = [ev.evaluate(query=q, expected_ids=[by_file[f][i]]) for q, f, i in labelled]
    hit = sum(r.metric_vals_dict['hit_rate'] for r in res) / len(res); mrr = sum(r.metric_vals_dict['mrr'] for r in res) / len(res)
    print(f'top {k}: hit rate {hit:.3f}, MRR {mrr:.3f}')
    if k == 1: print('missed:', [q for (q, _, _), r in zip(labelled, res) if r.metric_vals_dict['hit_rate'] == 0])`;
const OUT_EVAL = String.raw`top 1: hit rate 0.625, MRR 0.625
missed: ['What happens if I do not pay?', 'How long until I get my money back?', 'Who delivers my parcel?']
top 3: hit rate 0.750, MRR 0.667`;
const PY_EXTRACT = String.raw`# 10. Structured extraction: turn a customer message into a typed object
from pydantic import BaseModel, Field, ValidationError
from llama_index.core.prompts import PromptTemplate
class Order(BaseModel):
    item: str = Field(description='what the customer wants')
    quantity: int = Field(description='how many')
    city: str = Field(description='delivery city')
json_script = iter(['{"item": "lawn suit", "quantity": 2, "city": "Multan"}', '{"item": "desi ghee", "quantity": "two kg", "city": "Lahore"}'])
seen_prompts = []
class ScriptedJSONLLM(CustomLLM):                  # a stand-in LLM that replies with JSON from a script
    @property
    def metadata(self): return LLMMetadata(context_window=4096, num_output=256, model_name='stand-in')
    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw): seen_prompts.append(prompt); return CompletionResponse(text=next(json_script))
    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw): yield self.complete(prompt)
extractor = ScriptedJSONLLM()
ask = PromptTemplate('Extract the order from this WhatsApp message: {msg}')
print('parsed:', repr(extractor.structured_predict(Order, ask, msg='Salam, 2 lawn suits chahiye, Multan bhej dein')))
print('the prompt LlamaIndex built includes the schema:', 'quantity' in seen_prompts[0] and 'integer' in seen_prompts[0], f'({len(seen_prompts[0])} characters)')
try: extractor.structured_predict(Order, ask, msg='2 kilo desi ghee to Lahore')
except ValidationError as e: print('refused ->', type(e).__name__, '|', e.errors()[0]['loc'], e.errors()[0]['type'])`;
const OUT_EXTRACT = String.raw`parsed: Order(item='lawn suit', quantity=2, city='Multan')
the prompt LlamaIndex built includes the schema: True (534 characters)
refused -> ValidationError | ('quantity',) int_parsing`;
const LIX_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. A document has 450 tokens. Chunk size 120, no overlap; the metadata adds 20 tokens to every chunk.
room_with_meta, room_without = 120 - 20, 120
print(f'P1 chunks with metadata {-(-450 // room_with_meta)}; if metadata did not count {-(-450 // room_without)}')

# P2. 1,000 documents of 4 nodes each; 50 documents change a day. Embedding calls per day
print(f'P2 re-embed everything {1000 * 4:,} calls; with a docstore that skips unchanged documents {50 * 4} calls')

# P3. 6 nodes retrieved; 3 nodes fit in one prompt. LLM calls per question
print(f'P3 refine {6} calls; compact {-(-6 // 3)} calls')

# P4. The right node's rank for 5 questions, top 3 retrieved (None = not found)
ranks = [1, 3, None, 2, 1]
hit = sum(r is not None for r in ranks) / len(ranks)
mrr = sum(1 / r for r in ranks if r) / len(ranks)
print(f'P4 hit rate {hit:.2f}; MRR {mrr:.3f}')

# P5. Scores 0.62, 0.41, 0.18, 0.05 with a similarity cutoff of 0.2
scores = [0.62, 0.41, 0.18, 0.05]
print(f'P5 kept {sum(s >= 0.2 for s in scores)} of {len(scores)}: {[s for s in scores if s >= 0.2]}')

# P6. a chat memory of 1,500 tokens; each turn (question + answer) is about 180 tokens. How many past turns fit?
print("P6", 1500 // 180, "turns")

# P7. condense_plus_context makes 2 LLM calls per turn (rewrite + answer), context makes 1. LLM calls for a 6-turn chat in each
print("P7 condense_plus_context %d, context %d" % (2 * 6 - 1, 6))   # the first turn has nothing to condense

# P8. top_k = 2 chunks of 512 tokens, a 400-token system prompt, 1,500 tokens of memory and a 50-token question: input tokens per turn
print("P8", 2 * 512 + 400 + 1500 + 50, "tokens")`;
const LIX_OUT_PRACTICE = String.raw`P1 chunks with metadata 5; if metadata did not count 4
P2 re-embed everything 4,000 calls; with a docstore that skips unchanged documents 200 calls
P3 refine 6 calls; compact 2 calls
P4 hit rate 0.80; MRR 0.567
P5 kept 2 of 4: [0.62, 0.41]
P6 8 turns
P7 condense_plus_context 11, context 6
P8 2974 tokens`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_CHAT = String.raw`from llama_index.core.memory import ChatMemoryBuffer
class ChatStandIn(CustomLLM):                      # a stand-in LLM for chat: answers with the context sentence that best matches the latest user message
    @property
    def metadata(self): return LLMMetadata(context_window=4096, num_output=128, model_name='stand-in')
    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw):
        system, _, convo = prompt.partition('\nuser: ')
        question = prompt.split('user: ')[-1].split('\n')[0]
        qw = {w.strip('?.,').lower() for w in question.split()} - {'is', 'a', 'the', 'for', 'to', 'how', 'does', 'there', 'on'}
        sents = [x.strip().rstrip('.') + '.' for x in system.replace('\n', ' ').split('. ') if len(x.split()) > 3 and 'context' not in x.lower()]
        return CompletionResponse(text=max(sents, key=lambda x: len(qw & {w.strip('?.,').lower() for w in x.split()})))
    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw): yield self.complete(prompt)
chat = index.as_chat_engine(chat_mode='context', llm=ChatStandIn(), memory=ChatMemoryBuffer.from_defaults(token_limit=1500), similarity_top_k=2)
for q in ('How long does delivery to Sindh take?', 'Is there a fee for cash on delivery?'):
    r = chat.chat(q)
    print('Q:', q); print('A:', str(r)); print('   sources:', [n.node.metadata['file'] for n in r.source_nodes])
print('history holds', len(chat.chat_history), 'messages:', [m.role.value for m in chat.chat_history])
chat.reset()
print('after reset:', len(chat.chat_history), 'messages')`;
const OUT_CHAT = String.raw`Q: How long does delivery to Sindh take?
A: Orders to Sindh, KPK and Balochistan take 4 to 6 days.
   sources: ['delivery.txt', 'delivery.txt']
Q: Is there a fee for cash on delivery?
A: Cash on delivery has a 150 rupee fee.
   sources: ['payment.txt', 'delivery.txt']
history holds 4 messages: ['user', 'assistant', 'user', 'assistant']
after reset: 0 messages`;

const PARTS = [
  ['documents and nodes', PY_NODES],
  ['ingestion pipeline', PY_INGEST],
  ['index and retriever', PY_RETRIEVE],
  ['query engines', PY_QUERY],
  ['filters and cutoffs', PY_FILTER],
  ['loading and saving', PY_STORE],
  ['workflows', PY_FLOW],
  ['agents and tools', PY_AGENT],
  ['evaluation', PY_EVAL],
  ['structured extraction', PY_EXTRACT],
  ['a chat engine with memory', PY_CHAT],
  ['practice: solutions', LIX_PY_PRACTICE],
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

const LIX_QA = [
  card('1. What is LlamaIndex, and how is it different from LangChain?', 'LlamaIndex is a framework for connecting LLMs to your data: loading, splitting, indexing, retrieving and answering, plus agents and event-driven workflows. LangChain started as a general toolkit for chaining calls and agents; LlamaIndex started from retrieval and has more built-in parts for it, such as ingestion pipelines, many index types, response modes and retrieval evaluation. Both now do RAG and agents, and many teams use one for retrieval and the other for orchestration.'),
  card('2. What are Documents and Nodes?', 'A Document is a whole source, such as a file or page, with metadata. A Node is a chunk of it made by a node parser such as SentenceSplitter. Nodes keep the document’s metadata and links to their source and neighbours (step 1: node 2 kept file and category, and linked to its source and to node 1). Metadata is counted in the chunk size by default, so long metadata means smaller chunks.'),
  card('3. Why use an ingestion pipeline?', 'It runs your transformations (split, extract metadata, embed) in order and can skip work already done. With a docstore, run 1 embedded 6 nodes, run 2 with nothing changed embedded 0, and run 3 after one file was edited re-embedded only its 2 nodes (step 2). That saves time and embedding costs when you re-index every day.'),
  card('4. What happens when you call query on a query engine?', 'The retriever finds the top nodes, optional postprocessors filter or rerank them, and the response synthesizer sends them with the question to the LLM. The response keeps source_nodes, so you can show citations. Response modes change the number of LLM calls: with 4 nodes, compact used 1 call and refine used 4 (step 4).'),
  card('5. How do you improve what gets retrieved?', 'Filter by metadata before ranking, such as only the returns category or one customer’s documents; drop weak matches with a similarity cutoff, so the app can say it does not know instead of answering from unrelated text (step 5); rerank the top results with a cross-encoder; and tune chunk size and top k. Measure each change with hit rate and MRR.'),
  card('6. How do you avoid re-embedding everything when the app restarts?', 'Persist the storage context to disk or use a real vector store such as Qdrant, Chroma, pgvector or Pinecone, then load it with load_index_from_storage. In step 6 building took 3 embedding calls and reloading took 0. SimpleDirectoryReader loads a folder and adds file metadata such as name, size, type and dates.'),
  card('7. What are LlamaIndex Workflows?', 'Event-driven programs: each step is an async function that receives an event and returns another, and the workflow ends at a StopEvent. Branching is just returning different events: in step 7 a question with no good matches ended early with a hand-off message instead of reaching the LLM. Workflows are checked before they run; one with no way to finish raised WorkflowConfigurationError.'),
  card('8. How do agents work in LlamaIndex?', 'Wrap functions with FunctionTool (the signature and docstring become the description) and query engines with QueryEngineTool, then give them to an agent such as FunctionAgent (for models with tool calling) or ReActAgent (for any text model). In step 8 the agent called order_status, then the shop_policy tool, then answered. Agents are built on Workflows, so you can stream their events.'),
  card('9. How do you evaluate retrieval?', 'Make a set of questions with the node that should be found, then measure hit rate (was it in the top k?) and MRR (how high was it?). In step 9 the stand-in keyword embeddings scored 0.625 at top 1 and 0.750 at top 3, and missed questions that used different words, such as money back for refunds. LlamaIndex can also generate question sets from your nodes and judge answers for faithfulness and relevance.'),
  card('10. How do you get structured data out of an LLM with LlamaIndex?', 'Describe the shape with Pydantic and call llm.structured_predict(Model, prompt). It uses tool calling where the model supports it, or adds the schema to the prompt (534 characters in step 10) and parses the reply. A reply with quantity two kg was refused with int_parsing, so plan a retry or a fallback. The same idea extracts fields from invoices, CVs or orders.'),
  card('11. Query engine or chat engine?', 'A query engine answers one question from retrieved chunks; a chat engine adds memory so follow-ups make sense. as_chat_engine with a ChatMemoryBuffer kept 4 messages after two turns, and reset() cleared them; keep one memory per user session (step 11).'),
  card('12. Why do follow-up questions break chat RAG, and how do you fix it?', '“And the fee?” has too few words to retrieve the right chunk. condense_plus_context rewrites it into a standalone question with the chat history before retrieving, at the cost of one more LLM call per turn (step 11, practice 7).'),
];

const LIX_PRACTICE_CARDS = [
  card('P1. Chunk size', 'A document has 450 tokens. The chunk size is 120 tokens with no overlap, and the metadata adds 20 tokens to every chunk. How many chunks do you get, and how many if metadata did not count?'),
  card('P2. Ingestion', 'You have 1,000 documents of 4 nodes each, and 50 documents change a day. How many embedding calls a day if you re-embed everything, and with a docstore that skips unchanged documents?'),
  card('P3. Response modes', 'A query retrieves 6 nodes, and 3 nodes fit in one prompt. How many LLM calls does refine make, and compact?'),
  card('P4. Hit rate and MRR', 'With the top 3 retrieved, the right node’s rank for 5 questions was 1, 3, not found, 2 and 1. What are the hit rate and MRR?'),
  card('P5. Cutoff', 'Retrieval scores are 0.62, 0.41, 0.18 and 0.05, and the similarity cutoff is 0.2. Which nodes are kept?'),
  card('P6. Memory size', 'A chat memory of 1,500 tokens, and each turn (question and answer) is about 180 tokens. How many past turns fit?'),
  card('P7. LLM calls', 'condense_plus_context makes 2 LLM calls a turn (rewrite, answer), except the first turn; context makes 1. How many calls for a 6-turn chat in each mode?'),
  card('P8. Tokens per turn', 'Top 2 chunks of 512 tokens, a 400-token system prompt, 1,500 tokens of memory and a 50-token question. How many input tokens per turn?'),
  card('Say it out loud', 'In one minute: “We have 5,000 policy PDFs and want a WhatsApp bot that answers from them. How would you build it with LlamaIndex?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-llamaindex',
  code,
  factsTitle: 'LlamaIndex',
  factsFoot: 'LlamaIndex turns documents into nodes, embeds them once with an ingestion pipeline, retrieves the closest ones and has the LLM answer from them. Filters, cutoffs and evaluation improve retrieval, storage avoids re-embedding, Workflows and agents add control flow and tools, and structured_predict turns text into typed data.',
  steps: [
  {
    label: 'Documents and nodes',
    title: 'Documents become nodes: chunks that keep their metadata and links to their neighbours',
    kind: 'Concept',
    body: [
      '<strong>LlamaIndex</strong> is a framework for connecting LLMs to your own data. Everything starts with a <strong>Document</strong>: the text of a file or page plus <strong>metadata</strong> such as file name and category.',
      'A <strong>node parser</strong> splits documents into <strong>nodes</strong>, the chunks that get embedded and retrieved. SentenceSplitter with a chunk size of 60 tokens turned our 3 policy files into <strong>6 nodes</strong>, cutting at sentence ends.',
      'Each node keeps its document’s metadata and <strong>relationships</strong>: node 2 links to its source document and to node 1 before it. Those links let you fetch neighbours or the whole document later.',
    ],
    example: { title: 'From file to nodes', steps: [
      'Document: delivery.txt with metadata',
      'SentenceSplitter: cut at sentences, 60 tokens',
      'Nodes: 2 per file',
      'Each node: text, metadata, links',
    ] },
    note: { title: 'In practice', text: 'By default metadata is counted inside the chunk size and is shown to the embedding model and the LLM. Long metadata means smaller chunks; LlamaIndex warns when the room left is under 50 tokens.' },
    plain: [
      { term: 'Document', means: 'A whole source with its metadata.', everyday: 'A full file in a cabinet.', ai: 'llama_index Document.' },
      { term: 'node', means: 'A chunk of a document.', everyday: 'One page of the file.', ai: 'TextNode.' },
      { term: 'node parser', means: 'Splits documents into nodes.', everyday: 'Cutting a book into pages.', ai: 'SentenceSplitter.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Documents', value: '3' },
      { label: 'Nodes', value: '6', hot: true },
      { label: 'Chunk size', value: '60 tokens' },
      { label: 'Node 2 links', value: 'source, previous' },
    ],
    view: () => row(
      table({ title: 'what a node carries', cols: ['node 2'],
        rows: [['tracking, packing, free delivery'], ['delivery.txt, delivery'], ['source document, node 1']], lead: (i) => ['text', 'metadata', 'links'][i] }),
      col(codeBox(PY_NODES, 'python', 'nodes.py'), output(OUT_NODES, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Ingestion pipeline',
    title: 'An ingestion pipeline: split and embed once, and skip documents that have not changed',
    kind: 'Step',
    body: [
      'An <strong>IngestionPipeline</strong> runs a list of transformations in order, here the splitter and then the embedding model. Each node comes out with its <strong>embedding</strong> (a 128-number vector from our stand-in model).',
      'Give it a <strong>docstore</strong> and it remembers a hash of each document. Run 1 made <strong>6 embedding calls</strong>. Run 2 with nothing changed made <strong>0</strong>. Run 3, after payment.txt was edited, re-embedded only its <strong>2 nodes</strong>.',
      'This matters when you re-index every night: you pay only for what changed. Attach a vector store too and the pipeline can also update or delete old nodes for an edited document.',
    ],
    example: { title: 'A typical pipeline', steps: [
      'Splitter: sentences or tokens',
      'Optional: extract titles or keywords',
      'Embedding model',
      'Docstore and vector store to skip and update',
    ] },
    note: { title: 'In practice', text: 'Set Settings.embed_model and Settings.llm once for the whole app; they replaced the older ServiceContext. Use the same embedding model for indexing and querying, or the vectors will not match.' },
    plain: [
      { term: 'transformation', means: 'One processing step on documents or nodes.', everyday: 'One station on a line.', ai: 'Splitter, extractor, embedder.' },
      { term: 'docstore', means: 'A store that remembers documents and hashes.', everyday: 'A list of files already filed.', ai: 'SimpleDocumentStore.' },
      { term: 'hash', means: 'A short fingerprint of the content.', everyday: 'A seal that breaks if the letter changes.', ai: 'Change detection.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Run 1', value: '6 embedding calls' },
      { label: 'Run 2, no change', value: '0 calls', hot: true },
      { label: 'Run 3, one file edited', value: '2 calls' },
      { label: 'Vector length', value: '128' },
    ],
    view: () => row(
      table({ title: 'embedding calls per run', cols: ['calls'],
        rows: [['6'], ['0'], ['2']], lead: (i) => ['first run', 'nothing changed', 'payment.txt edited'][i], rowTone: (i) => (i === 0 ? '' : 'keep') }),
      col(codeBox(PY_INGEST, 'python', 'ingestion.py'), output(OUT_INGEST, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Index and retriever',
    title: 'An index and a retriever: find the nodes closest to a question',
    kind: 'Step',
    body: [
      'A <strong>VectorStoreIndex</strong> holds the nodes and their embeddings. <strong>as_retriever(similarity_top_k=2)</strong> gives a retriever that embeds the question and returns the 2 closest nodes, each with a <strong>score</strong>.',
      'The delivery-to-Sindh question found delivery.txt first (0.5), the food-returns question found returns.txt (0.31), and the cash-on-delivery fee found payment.txt (0.55).',
      'Scores are cosine similarities from our stand-in embeddings, which only match shared words. Real embedding models also match meaning, such as “money back” and “refund”.',
    ],
    example: { title: 'Retrieval', steps: [
      'Embed the question',
      'Compare with every node’s vector',
      'Return the top k with scores',
      'A vector database does this at scale',
    ] },
    note: { title: 'In practice', text: 'VectorStoreIndex is the default; LlamaIndex also has summary, keyword-table, tree and property-graph indexes for other needs. The in-memory store is for small data; plug in Qdrant, Chroma, pgvector, Pinecone or MongoDB Atlas for production.' },
    plain: [
      { term: 'index', means: 'A structure for finding nodes fast.', everyday: 'The index at the back of a book.', ai: 'VectorStoreIndex.' },
      { term: 'retriever', means: 'Returns the nodes closest to a question.', everyday: 'A librarian fetching pages.', ai: 'as_retriever().' },
      { term: 'top k', means: 'How many nodes to return.', everyday: 'The top 3 search results.', ai: 'similarity_top_k.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Top k', value: '2' },
      { label: 'Delivery question', value: 'delivery.txt, 0.5' },
      { label: 'Returns question', value: 'returns.txt, 0.31' },
      { label: 'Right file first', value: '3 of 3', hot: true },
    ],
    view: () => row(
      table({ title: 'top hit for each question', cols: ['file', 'score'],
        rows: [['delivery.txt', '0.5'], ['returns.txt', '0.31'], ['payment.txt', '0.55']], lead: (i) => ['delivery to Sindh', 'return food items', 'cash on delivery fee'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_RETRIEVE, 'python', 'retriever.py'), output(OUT_RETRIEVE, { title: 'Output', tone: () => 'keep' })),
    ),
  },
  {
    label: 'Query engines',
    title: 'A query engine: retrieve, then have the LLM write an answer; response modes change how many calls that takes',
    kind: 'Step',
    body: [
      'A <strong>query engine</strong> joins a retriever with a <strong>response synthesizer</strong>: it retrieves nodes, puts them in a prompt with the question and asks the LLM. The response keeps <strong>source_nodes</strong>, so you can show where the answer came from.',
      'Our stand-in LLM, which picks the best-matching sentence, answered “Orders to Sindh, KPK and Balochistan take 4 to 6 days.” from delivery.txt.',
      'The <strong>response mode</strong> decides how nodes reach the LLM. With 4 nodes, <strong>compact</strong> packed them into <strong>1 call</strong>; <strong>refine</strong> made <strong>4 calls</strong>, one per node, improving the answer each time and sending about three times as many characters. <strong>tree_summarize</strong> also used 1 call here.',
    ],
    example: { title: 'Choosing a mode', steps: [
      'compact (default): fewest calls',
      'refine: one call per node, careful but slow',
      'tree_summarize: summarise in layers, for many nodes',
      'no_text: return nodes only, no LLM',
    ] },
    note: { title: 'In practice', text: 'Show source_nodes as citations in your UI: users trust answers they can check. Refine costs more and is slower, so use it only when answers must pull carefully from many nodes.' },
    plain: [
      { term: 'query engine', means: 'Retriever plus an LLM answer.', everyday: 'A librarian who also explains.', ai: 'as_query_engine().' },
      { term: 'response synthesizer', means: 'Builds the answer from nodes.', everyday: 'Writing a summary from notes.', ai: 'get_response_synthesizer.' },
      { term: 'source nodes', means: 'The nodes an answer used.', everyday: 'Footnotes.', ai: 'Citations.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Answer', value: '4 to 6 days' },
      { label: 'compact', value: '1 LLM call', hot: true },
      { label: 'refine', value: '4 LLM calls' },
      { label: 'tree_summarize', value: '1 LLM call' },
    ],
    view: () => row(
      table({ title: '4 nodes, one question', cols: ['LLM calls', 'prompt characters'],
        rows: [['1', '901'], ['4', '2,698'], ['1', '937']], lead: (i) => ['compact', 'refine', 'tree_summarize'][i], rowTone: (i) => (i === 1 ? 'drop' : 'keep') }),
      col(codeBox(PY_QUERY, 'python', 'query_engine.py'), output(OUT_QUERY, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'hot' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Filters and cutoffs',
    title: 'Narrow the search: filter by metadata before ranking, and drop weak matches after',
    kind: 'Step',
    body: [
      '<strong>Metadata filters</strong> limit the search before ranking. “How long until I get my money back?” searched all files and returned returns, payment and delivery nodes. With <strong>category = returns</strong>, only returns nodes came back.',
      'Filters are how you keep one customer’s or one company’s documents apart, or search only recent ones. Put the fields you will filter on into metadata when you ingest.',
      'A <strong>SimilarityPostprocessor</strong> drops nodes below a score. With a cutoff of 0.2, the free-delivery question kept <strong>2</strong> nodes, while Gilgit and the weather kept <strong>0</strong>. With nothing left, your app can say it does not know instead of answering from unrelated text.',
    ],
    example: { title: 'Before and after ranking', steps: [
      'Before: metadata filters (category, user, date)',
      'Ranking: vector similarity, top k',
      'After: similarity cutoff',
      'After: rerank with a cross-encoder',
    ] },
    note: { title: 'In practice', text: 'Pick the cutoff from your own data: look at scores for questions you can and cannot answer. Postprocessors also include rerankers and the sentence-window and long-context reordering helpers (10 Reranking).' },
    plain: [
      { term: 'metadata filter', means: 'Only search nodes with certain fields.', everyday: 'Only look in the returns drawer.', ai: 'MetadataFilters.' },
      { term: 'postprocessor', means: 'Changes the node list after retrieval.', everyday: 'A second check of search results.', ai: 'Node postprocessor.' },
      { term: 'cutoff', means: 'The lowest score kept.', everyday: 'A pass mark.', ai: 'similarity_cutoff.' },
    ],
    lines: part(5),
    facts: [
      { label: 'With filter', value: 'returns only' },
      { label: 'Cutoff', value: '0.2' },
      { label: 'Free delivery', value: '2 kept' },
      { label: 'Weather', value: '0 kept', hot: true },
    ],
    view: () => row(
      table({ title: 'similarity cutoff 0.2', cols: ['best score', 'kept'],
        rows: [['0.5', '2'], ['0.11', '0'], ['0.0', '0']], lead: (i) => ['Is delivery free on big orders?', 'Do you deliver to Gilgit?', 'What is the weather today?'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_FILTER, 'python', 'filters.py'), output(OUT_FILTER, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i >= 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Loading and saving',
    title: 'Load a folder of files, save the index to disk, and load it again without re-embedding',
    kind: 'Step',
    body: [
      '<strong>SimpleDirectoryReader</strong> reads a folder and makes one Document per file, adding <strong>file metadata</strong>: name, size, type and dates. It reads text, PDF, Word and more; <strong>LlamaHub</strong> has readers for Notion, Google Drive, Slack, databases and many other sources.',
      'Building the index from the 3 files made 3 embedding calls. <strong>persist</strong> saved the index as JSON files: the docstore, the vector store and the index store.',
      '<strong>load_index_from_storage</strong> brought it back with <strong>0 embedding calls</strong>, and the top hit for a test question was the same. Without this, every restart would re-embed everything.',
    ],
    example: { title: 'Keeping an index', steps: [
      'SimpleDirectoryReader(folder).load_data()',
      'VectorStoreIndex.from_documents(...)',
      'storage_context.persist(dir)',
      'load_index_from_storage(...) on start-up',
    ] },
    note: { title: 'In practice', text: 'Local JSON files suit small projects. For production, keep vectors in a vector database and documents in a docstore such as MongoDB or Redis, so several servers share one index. LlamaParse is LlamaIndex’s hosted parsing service for hard PDFs with tables.' },
    plain: [
      { term: 'reader', means: 'Turns files or apps into Documents.', everyday: 'A scanner for paper files.', ai: 'SimpleDirectoryReader, LlamaHub.' },
      { term: 'persist', means: 'Save to disk.', everyday: 'Saving a file.', ai: 'storage_context.persist.' },
      { term: 'storage context', means: 'Where docs, vectors and index info live.', everyday: 'The filing cabinet and its drawers.', ai: 'StorageContext.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Files read', value: '3' },
      { label: 'Build', value: '3 embedding calls' },
      { label: 'Reload', value: '0 embedding calls', hot: true },
      { label: 'Same top hit', value: 'yes' },
    ],
    view: () => row(
      table({ title: 'saved files', cols: ['holds'],
        rows: [['nodes and documents'], ['vectors'], ['which index uses what']], lead: (i) => ['docstore.json', 'default__vector_store.json', 'index_store.json'][i] }),
      col(codeBox(PY_STORE, 'python', 'storage.py'), output(OUT_STORE, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Workflows',
    title: 'Workflows: steps that react to events, so you can branch, loop and run things in parallel',
    kind: 'Step',
    body: [
      'A <strong>Workflow</strong> is a class of <strong>steps</strong>: async functions marked with @step that receive an <strong>event</strong> and return another. It starts with a StartEvent and ends when a step returns a <strong>StopEvent</strong>. The event types in each step’s signature define the flow.',
      'Our shop workflow retrieved with a cutoff. If nodes were left, it sent a <strong>Retrieved</strong> event to the answer step; if not, it stopped at once with a hand-off message. The free-delivery question got an answer from delivery.txt; Gilgit got “a person will reply soon”.',
      'Workflows are checked before they run: one with no step that can finish raised <strong>WorkflowConfigurationError</strong> instead of hanging.',
    ],
    example: { title: 'The shop workflow', steps: [
      'StartEvent: the question',
      'retrieve: Retrieved, or StopEvent if nothing matches',
      'answer: StopEvent with the reply and source',
      'run(question=...) returns the result',
    ] },
    note: { title: 'In practice', text: 'Steps can emit several events to run work in parallel, wait for all of them, keep shared state in a Context, and stream progress. They play the same role as LangGraph graphs; LlamaIndex agents are built on them.' },
    plain: [
      { term: 'workflow', means: 'Steps connected by events.', everyday: 'Departments passing forms.', ai: 'llama_index Workflow.' },
      { term: 'event', means: 'A typed message between steps.', everyday: 'A form with set fields.', ai: 'Event subclass.' },
      { term: 'StopEvent', means: 'The event that ends a run.', everyday: 'The final stamp.', ai: 'Workflow result.' },
    ],
    lines: part(7),
    facts: [
      { label: 'Steps', value: 'retrieve, answer' },
      { label: 'Free delivery', value: 'answered' },
      { label: 'Gilgit', value: 'handed to a person', hot: true },
      { label: 'No way to finish', value: 'error before running' },
    ],
    view: () => row(
      table({ title: 'two questions through the workflow', cols: ['path', 'result'],
        rows: [['retrieve, answer', 'from delivery.txt'], ['retrieve, stop', 'a person will reply']], lead: (i) => ['Is delivery free on big orders?', 'Do you deliver to Gilgit?'][i], rowTone: (i) => (i === 0 ? 'keep' : 'hot') }),
      col(codeBox(PY_FLOW, 'python', 'workflow.py'), output(OUT_FLOW, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'hot' : 'drop') })),
    ),
  },
  {
    label: 'Agents and tools',
    title: 'An agent: tools from functions and from the query engine, chosen by the LLM in a loop',
    kind: 'Step',
    body: [
      '<strong>FunctionTool.from_defaults</strong> turns a function into a tool; the LLM sees its signature and docstring. <strong>QueryEngineTool</strong> wraps a whole query engine, so the agent can search your documents as one of its tools.',
      'Our <strong>ReActAgent</strong>, with a scripted LLM, first called <strong>order_status</strong> for A17 (shipped on Dec 16 with TCS), then <strong>shop_policy</strong> for delivery time to Sindh (4 to 6 days), then answered with both.',
      'ReActAgent works with any text model by writing Thought, Action and Answer lines. <strong>FunctionAgent</strong> uses the provider’s tool calling and is the better choice when the model supports it.',
    ],
    example: { title: 'The agent’s run', steps: [
      'Action: order_status, A17',
      'Action: shop_policy, delivery to Sindh',
      'Answer: both facts together',
      'Events streamed for each tool call',
    ] },
    note: { title: 'In practice', text: 'Agents run on Workflows, so you can stream ToolCall and ToolCallResult events to a UI. AgentWorkflow lets several agents hand off to each other. Give tools clear names and descriptions, because the LLM picks from them.' },
    plain: [
      { term: 'FunctionTool', means: 'A function the agent can call.', everyday: 'A phone number on a fridge.', ai: 'Tool from a function.' },
      { term: 'QueryEngineTool', means: 'Your documents as a tool.', everyday: 'Asking the librarian.', ai: 'RAG as a tool.' },
      { term: 'ReAct', means: 'Think, act, observe, repeat.', everyday: 'Working through a checklist.', ai: 'ReActAgent.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Tools', value: '2' },
      { label: 'order_status', value: 'shipped Dec 16' },
      { label: 'shop_policy', value: '4 to 6 days' },
      { label: 'Answer', value: 'both facts', hot: true },
    ],
    view: () => row(
      table({ title: 'tool calls in order', cols: ['result'],
        rows: [['shipped on Dec 16 with TCS'], ['4 to 6 days to Sindh']], lead: (i) => ['order_status', 'shop_policy'][i] }),
      col(codeBox(PY_AGENT, 'python', 'agent.py'), output(OUT_AGENT, { title: 'Output', tone: (i) => (i === 3 ? 'hot' : i > 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Evaluation',
    title: 'Measure retrieval: hit rate and MRR over questions whose right node you know',
    kind: 'Step',
    body: [
      'You cannot improve what you do not measure. Write questions and the node that should answer each, then run <strong>RetrieverEvaluator</strong>. <strong>Hit rate</strong> is the share of questions whose right node was in the top k; <strong>MRR</strong> rewards finding it high up (1 for first, 1/2 for second, 1/3 for third).',
      'Over 8 questions, top 1 scored hit rate <strong>0.625</strong>; top 3 scored <strong>0.750</strong> with MRR <strong>0.667</strong>. The misses used different words from the text: “money back” for refunds, “do not pay” for payment.',
      'That is exactly where real embeddings, hybrid search or rewriting the question help. Change one thing at a time and keep the question set fixed, so the numbers stay comparable.',
    ],
    example: { title: 'An evaluation loop', steps: [
      'Write 50 to 100 real questions with answers',
      'Measure hit rate and MRR',
      'Change one thing (chunk size, model, top k)',
      'Measure again; keep what helps',
    ] },
    note: { title: 'In practice', text: 'LlamaIndex can generate question sets from your nodes with an LLM, and has evaluators for answer faithfulness and relevance. 10 RAG Evaluation covers these metrics in depth.' },
    plain: [
      { term: 'hit rate', means: 'Share of questions with the right node in the top k.', everyday: 'How often the book was on the shelf you checked.', ai: 'Recall at k.' },
      { term: 'MRR', means: 'Average of 1 over the right node’s rank.', everyday: 'Extra credit for finding it first.', ai: 'Mean reciprocal rank.' },
      { term: 'question set', means: 'Questions with known answers.', everyday: 'An answer key.', ai: 'Golden dataset.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Questions', value: '8' },
      { label: 'Top 1 hit rate', value: '0.625' },
      { label: 'Top 3 hit rate', value: '0.750', hot: true },
      { label: 'Top 3 MRR', value: '0.667' },
    ],
    view: () => row(
      table({ title: '8 questions, stand-in embeddings', cols: ['hit rate', 'MRR'],
        rows: [['0.625', '0.625'], ['0.750', '0.667']], lead: (i) => ['top 1', 'top 3'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_EVAL, 'python', 'evaluate.py'), output(OUT_EVAL, { title: 'Output', tone: (i) => (i === 1 ? 'drop' : i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Structured extraction',
    title: 'Structured extraction: turn a customer message into a typed object',
    kind: 'Step',
    body: [
      'Describe the shape you want as a <strong>Pydantic</strong> model, here an Order with item, quantity and city, and call <strong>llm.structured_predict(Order, prompt, ...)</strong>.',
      'For a model with tool calling, LlamaIndex sends the schema as a tool. For our stand-in it added the schema to the prompt (<strong>534 characters</strong>) and parsed the reply: “2 lawn suits chahiye, Multan bhej dein” became Order(item=lawn suit, quantity=2, city=Multan).',
      'A reply with quantity “two kg” was refused with <strong>int_parsing</strong>. Plan for that: retry with the error, ask the customer, or allow a text field and clean it up yourself.',
    ],
    example: { title: 'Uses', steps: [
      'WhatsApp message to an order',
      'Invoice PDF to line items',
      'CV to skills and years',
      'Support ticket to category and urgency',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: documents to nodes with metadata, an ingestion pipeline that skips unchanged files, a vector index and retriever, a query engine with a response mode and citations, filters and cutoffs, a persisted or external store, Workflows and agents with tools, retrieval evaluation, and structured extraction.' },
    plain: [
      { term: 'structured_predict', means: 'Ask the LLM for a typed object.', everyday: 'Filling a form from a letter.', ai: 'Pydantic program.' },
      { term: 'schema', means: 'The fields and types wanted.', everyday: 'The boxes on the form.', ai: 'Pydantic model.' },
      { term: 'extraction', means: 'Pulling fields out of text.', everyday: 'Copying details from a note.', ai: 'Information extraction.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Schema in prompt', value: '534 characters' },
      { label: 'Message 1', value: 'parsed', hot: true },
      { label: 'quantity: two kg', value: 'int_parsing' },
      { label: 'Fields', value: 'item, quantity, city' },
    ],
    view: () => row(
      col(
        table({ title: 'two WhatsApp messages', cols: ['result'],
          rows: [['lawn suit, 2, Multan'], ['refused: quantity not a number']], lead: (i) => ['2 lawn suits, Multan', '2 kilo desi ghee, Lahore'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
        callout('Split documents into nodes with metadata, ingest once and skip unchanged files, retrieve with filters and a cutoff, answer with citations, persist the index, add Workflows and agents for control and tools, measure hit rate and MRR, and extract typed data with structured_predict.', 'hot'),
      ),
      col(codeBox(PY_EXTRACT, 'python', 'extract.py'), output(OUT_EXTRACT, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Chat engine',
    title: 'A chat engine: retrieval with memory across turns',
    kind: 'Toolkit',
    body: [
      'A query engine answers one question; a <strong>chat engine</strong> keeps the conversation. <code>index.as_chat_engine(chat_mode="context", memory=ChatMemoryBuffer…)</code> retrieves for each new message, puts the chunks in the system prompt, and sends the chat history along: delivery to Sindh came from delivery.txt, and the cash-on-delivery fee (150 rupees) from payment.txt.',
      'The memory held 4 messages after two turns, user and assistant alternating, capped by <code>token_limit</code>; <code>reset()</code> clears it for a new conversation. In a web app, keep one engine or memory per user session.',
      'The chat modes differ in how they treat follow-ups. <code>context</code> retrieves with the latest message only, so “and to Punjab?” may find nothing useful; <code>condense_plus_context</code> first asks the LLM to rewrite the follow-up into a standalone question, at the cost of an extra call per turn (practice 7). The LLM here is a stand-in that picks the best-matching context sentence.',
    ],
    example: { title: 'Pick the chat mode', steps: [
      'Single questions: a query engine.',
      'Chat where each message stands alone: context.',
      'Chat with follow-ups (“and the fee?”): condense_plus_context.',
      'Chat that also uses tools: an agent (step 8).',
    ] },
    note: { title: 'Watch out', text: 'Memory costs tokens on every turn (practice 8). Cap it with token_limit, reset it between users, and never share one engine’s memory across sessions, or one customer’s questions leak into another’s answers.' },
    plain: [
      { term: 'chat engine', means: 'A query engine that keeps conversation history.', everyday: 'A help desk that remembers what you already said.', ai: 'Chat over your documents.' },
      { term: 'ChatMemoryBuffer', means: 'Stores recent messages up to a token limit.', everyday: 'A notepad that drops the oldest page.', ai: 'token_limit 1,500.' },
      { term: 'condense question', means: 'Rewrite a follow-up into a standalone question.', everyday: '“And Punjab?” becomes “How long is delivery to Punjab?”', ai: 'Better retrieval.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Turn 1 source', value: 'delivery.txt' },
      { label: 'Turn 2 source', value: 'payment.txt', hot: true },
      { label: 'Memory after 2 turns', value: '4 messages' },
      { label: 'After reset()', value: '0 messages' },
    ],
    view: () => row(
      table({ title: 'chat modes', cols: ['retrieves with', 'LLM calls a turn'], lead: (i) => ['context', 'condense_plus_context', 'condense_question'][i],
        rows: [['latest message', '1'], ['rewritten question', '2'], ['rewritten question', '2']], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_CHAT, 'python', 'chat_engine.py'), output(OUT_CHAT, { title: 'Output', tone: (i) => (i === 4 ? 'hot' : i === 6 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about LlamaIndex',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 1, 2, 4 and 9 come up most: LlamaIndex against LangChain, documents and nodes, what a query engine does, and how you measure retrieval. Be ready to explain how you would stop the bot answering when nothing relevant is found.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe one RAG app you would build with it: the readers, splitter and metadata, the ingestion pipeline and vector store, top k, filters and cutoff, the response mode and citations, the workflow or agent around it, and the question set you would measure with.' },
    view: () => row(col(...LIX_QA.slice(0, 6)), col(...LIX_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel), which need no imports.',
      'Exercise 1 is chunk size; 2 is ingestion; 3 is response modes; 4 is hit rate and MRR; 5 is cutoffs; 6 is memory size; 7 is LLM calls; 8 is tokens per turn.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Build a policy assistant for a shop you know: load its policy files with SimpleDirectoryReader, ingest them with a pipeline into MongoDB Atlas Vector Search or Qdrant, answer with citations and a similarity cutoff, hand unanswerable questions to a person in a Workflow, extract orders from messages with structured_predict, and track hit rate on 30 real customer questions.' },
    lines: part(12),
    view: () => row(
      col(...LIX_PRACTICE_CARDS),
      col(
        codeBox(LIX_PY_PRACTICE, 'python', 'practice.py'),
        output(LIX_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
