// 12 · LangChain: the framework most teams meet first for LLM apps.
// One interface for chat models, prompt templates, chains with the pipe
// (LCEL), structured output, tools, the create_agent loop, middleware for
// limits and approvals, retrieval (RAG), retries, fallbacks and caching, and
// callbacks for seeing what ran. 11 Agent Orchestration covers graphs and
// checkpoints; 12 LangGraph goes deeper on them.
//
// Every output below was printed by Python 3.13 with langchain 1.7,
// langchain-core 1.9.5 and langgraph 1.3.5 (run, not typed). The LangChain
// code is real; scripted fake chat models from langchain-core stand in for
// real providers, so replies are fixed in code. The tiny embedding class,
// the failure rate and the shop data are made up (marked there). Timings
// come from one run and will differ on your machine. Snippets share a
// session.//
// Added in December 2026 after a gap check: a toolkit step (stream and
// astream, trim_messages, per-session history) and practice 6 to 8, run with
// the same versions and scripted fake models.

import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_MODEL = String.raw`import random, time
from pydantic import BaseModel, Field
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel, FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
# 1. One interface for every chat model: messages in, a message out
class ScriptedModel(GenericFakeChatModel):            # a stand-in model that replies from a script; real ones share the interface
    def bind_tools(self, tools, **kw): return self
model = ScriptedModel(messages=iter([AIMessage('Lahore is the capital of Punjab.')]))
reply = model.invoke([SystemMessage('Answer in one sentence.'), HumanMessage('What is the capital of Punjab?')])
print(type(reply).__name__, '->', reply.content)
print('every chat model has:', [m for m in ('invoke', 'batch', 'stream', 'ainvoke', 'bind_tools', 'with_structured_output') if hasattr(model, m)])
print('message roles:', [type(m).__name__ for m in (SystemMessage('rules'), HumanMessage('question'), AIMessage('answer'), ToolMessage('result', tool_call_id='c1'))])`;
const OUT_MODEL = String.raw`AIMessage -> Lahore is the capital of Punjab.
every chat model has: ['invoke', 'batch', 'stream', 'ainvoke', 'bind_tools', 'with_structured_output']
message roles: ['SystemMessage', 'HumanMessage', 'AIMessage', 'ToolMessage']`;
const PY_PROMPT = String.raw`# 2. Prompt templates: fixed wording with named blanks, filled at run time
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([('system', 'You are a helpful {role}. Reply in {language}.'),
                                           MessagesPlaceholder('history'), ('human', '{question}')])
print('blanks to fill:', sorted(prompt.input_variables))
msgs = prompt.format_messages(role='shop assistant', language='English', history=[HumanMessage('Hi'), AIMessage('Hello! How can I help?')], question='Do you deliver to Multan?')
for m in msgs: print(f'  {type(m).__name__:13} {m.content}')
try: prompt.format_messages(role='shop assistant', history=[], question='Hi')
except KeyError as e: print('missing a blank ->', type(e).__name__, e)`;
const OUT_PROMPT = String.raw`blanks to fill: ['history', 'language', 'question', 'role']
  SystemMessage You are a helpful shop assistant. Reply in English.
  HumanMessage  Hi
  AIMessage     Hello! How can I help?
  HumanMessage  Do you deliver to Multan?
missing a blank -> KeyError 'language'`;
const PY_CHAIN = String.raw`# 3. Chains with the pipe: prompt | model | parser, and every chain can invoke, batch and stream
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
simple = ChatPromptTemplate.from_messages([('human', 'Write a short product title for: {item}')])
writer = FakeListChatModel(responses=['Handmade Leather Wallet', 'Cotton Lawn Suit, 3 Piece', 'Pure Desi Ghee, 1 kg', 'Brass Table Lamp'])
chain = simple | writer | StrOutputParser()
print('chain steps:', [type(s).__name__ for s in chain.steps])
print('invoke:', chain.invoke({'item': 'brown leather wallet'}))
print('batch:', chain.batch([{'item': 'lawn suit'}, {'item': 'desi ghee'}]))
streamer = ScriptedModel(messages=iter([AIMessage('Your order ships tomorrow from Lahore.')]))
pieces = list((simple | streamer | StrOutputParser()).stream({'item': 'x'}))
print(f'stream: {len(pieces)} pieces, first {pieces[:3]}')
both = RunnableParallel(title=simple | writer | StrOutputParser(), words=RunnableLambda(lambda d: len(d['item'].split())))
print('parallel:', both.invoke({'item': 'brass table lamp'}))`;
const OUT_CHAIN = String.raw`chain steps: ['ChatPromptTemplate', 'FakeListChatModel', 'StrOutputParser']
invoke: Handmade Leather Wallet
batch: ['Cotton Lawn Suit, 3 Piece', 'Pure Desi Ghee, 1 kg']
stream: 11 pieces, first ['Your', ' ', 'order']
parallel: {'title': 'Brass Table Lamp', 'words': 3}`;
const PY_STRUCT = String.raw`# 4. Structured output: describe the shape, parse the reply, and handle replies that do not fit
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
class Order(BaseModel):
    item: str = Field(description='what the customer wants')
    quantity: int = Field(description='how many')
    city: str = Field(description='delivery city')
parser = PydanticOutputParser(pydantic_object=Order)
print(f'format instructions added to the prompt: {len(parser.get_format_instructions())} characters')
replies = ['{"item": "lawn suit", "quantity": 2, "city": "Multan"}', '{"item": "lawn suit", "quantity": "two", "city": "Multan"}',
           'Sure! 2 lawn suits to Multan.']
for r in replies:
    try: print('parsed  ->', repr(parser.parse(r)))
    except OutputParserException as e:
        lines = str(e).splitlines()
        print('refused ->', lines[0].split(' from completion')[0] + ' | ' + ' '.join(l.strip() for l in lines[1:3]).split(' [')[0] if 'Got:' in lines[0] else lines[0][:60])`;
const OUT_STRUCT = String.raw`format instructions added to the prompt: 758 characters
parsed  -> Order(item='lawn suit', quantity=2, city='Multan')
refused -> Failed to parse Order | quantity Input should be a valid integer, unable to parse string as an integer
refused -> Invalid json output: Sure! 2 lawn suits to Multan.`;
const PY_TOOLS = String.raw`# 5. Tools: a typed function with a docstring becomes a tool the model can call
from langchain_core.tools import tool
from pydantic import ValidationError
@tool
def order_status(order_id: str) -> str:
    """Look up the delivery status of an order by its id."""
    return {'A17': 'shipped on Dec 16, arriving Dec 19'}.get(order_id, 'no such order')
@tool
def refund(order_id: str, amount: int) -> str:
    """Refund an amount in dollars for an order."""
    return f'refunded {amount} dollars for {order_id}'
print('name:', refund.name, '| description:', refund.description)
print('schema sent to the model:', refund.args_schema.model_json_schema()['properties'], 'required', refund.args_schema.model_json_schema()['required'])
print('run it:', refund.invoke({'order_id': 'A17', 'amount': 40}))
try: refund.invoke({'order_id': 'A17', 'amount': 'forty'})
except ValidationError as e: print('bad arguments ->', e.errors()[0]['loc'], e.errors()[0]['type'])`;
const OUT_TOOLS = String.raw`name: refund | description: Refund an amount in dollars for an order.
schema sent to the model: {'order_id': {'title': 'Order Id', 'type': 'string'}, 'amount': {'title': 'Amount', 'type': 'integer'}} required ['order_id', 'amount']
run it: refunded 40 dollars for A17
bad arguments -> ('amount',) int_parsing`;
const PY_AGENT = String.raw`# 6. An agent: the model asks for tools, LangChain runs them and loops until there is an answer
from langchain.agents import create_agent
script = iter([AIMessage('', tool_calls=[{'name': 'order_status', 'args': {'order_id': 'A17'}, 'id': 'call_1'}]),
               AIMessage('Your order A17 shipped on Dec 16 and should arrive on Dec 19.')])
agent = create_agent(ScriptedModel(messages=script), tools=[order_status, refund], system_prompt='You help customers with orders.')
out = agent.invoke({'messages': [HumanMessage('Where is my order A17?')]})
for m in out['messages']:
    print(f'{type(m).__name__:12}', m.content or m.tool_calls[0]['name'] + str(m.tool_calls[0]['args']))`;
const OUT_AGENT = String.raw`HumanMessage Where is my order A17?
AIMessage    order_status{'order_id': 'A17'}
ToolMessage  shipped on Dec 16, arriving Dec 19
AIMessage    Your order A17 shipped on Dec 16 and should arrive on Dec 19.`;
const PY_MIDDLE = String.raw`# 7. Middleware: limits and approvals wrapped around the agent loop
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
looping = iter([AIMessage('', tool_calls=[{'name': 'order_status', 'args': {'order_id': 'Z9'}, 'id': f'c{i}'}]) for i in range(100)])
capped = create_agent(ScriptedModel(messages=looping), tools=[order_status], middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior='end')])
out = capped.invoke({'messages': [HumanMessage('Where is order Z9?')]})
print(f'a model that keeps calling tools: stopped after {sum(isinstance(m, ToolMessage) for m in out["messages"])} tool calls ->', out['messages'][-1].content)
script = iter([AIMessage('', tool_calls=[{'name': 'refund', 'args': {'order_id': 'A17', 'amount': 40}, 'id': 'c1'}]), AIMessage('Done: 40 dollars refunded for A17.')])
guarded = create_agent(ScriptedModel(messages=script), tools=[refund], middleware=[HumanInTheLoopMiddleware(interrupt_on={'refund': True})], checkpointer=InMemorySaver())
cfg = {'configurable': {'thread_id': 'run-1'}}
out = guarded.invoke({'messages': [HumanMessage('Refund order A17')]}, cfg)
req = out['__interrupt__'][0].value
print('paused for approval:', req['action_requests'][0]['name'], req['action_requests'][0]['args'], '| allowed:', req['review_configs'][0]['allowed_decisions'])
out = guarded.invoke(Command(resume={'decisions': [{'type': 'approve'}]}), cfg)
print('after approve:', [m.content for m in out['messages'] if isinstance(m, ToolMessage)], '->', out['messages'][-1].content)`;
const OUT_MIDDLE = String.raw`a model that keeps calling tools: stopped after 3 tool calls -> Model call limits exceeded: run limit (3/3)
paused for approval: refund {'order_id': 'A17', 'amount': 40} | allowed: ['approve', 'edit', 'reject', 'respond']
after approve: ['refunded 40 dollars for A17'] -> Done: 40 dollars refunded for A17.`;
const PY_RAG = String.raw`# 8. Retrieval: split documents, embed them, search, and put the best chunks into the prompt
import hashlib, math
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
class WordHashEmbeddings(Embeddings):                     # tiny stand-in embedding: hashed words, so shared words mean similar vectors
    def _vec(self, text):
        v = [0.0] * 64
        for w in text.lower().replace('.', ' ').replace(',', ' ').split(): v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1; return [x / n for x in v]
    def embed_documents(self, texts): return [self._vec(t) for t in texts]
    def embed_query(self, text): return self._vec(text)
policy = ('Delivery. Orders inside Punjab arrive in 2 to 3 days. Orders to Sindh, KPK and Balochistan take 4 to 6 days. '
          'Returns. You can return unworn clothes within 7 days of delivery. Food items cannot be returned. '
          'Payment. We accept cash on delivery, bank transfer and JazzCash. Cash on delivery has a 150 rupee fee.')
chunks = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=0, separators=['. '], keep_separator='end').split_documents([Document(policy, metadata={'source': 'policy.txt'})])
print(f'{len(chunks)} chunks, longest {max(len(c.page_content) for c in chunks)} characters')
retriever = InMemoryVectorStore.from_documents(chunks, WordHashEmbeddings()).as_retriever(search_kwargs={'k': 2})
for q in ('How many days for delivery to Sindh?', 'Can I return food items?'):
    print(f'{q!r} ->', [' '.join(d.page_content.split()[:5]) + ' ...' for d in retriever.invoke(q)])
rag_prompt = ChatPromptTemplate.from_messages([('system', 'Answer only from this context:\n{context}'), ('human', '{question}')])
seen = {}
rag = ({'context': retriever | RunnableLambda(lambda docs: '\n'.join(d.page_content for d in docs)), 'question': RunnablePassthrough()}
       | rag_prompt | RunnableLambda(lambda p: seen.setdefault('prompt', p) and p) | FakeListChatModel(responses=['There is a 150 rupee fee.']) | StrOutputParser())
print('answer:', rag.invoke('Is there a fee for cash on delivery?'), '| context sent:', seen['prompt'].messages[0].content.count('\n') + 1, 'lines')`;
const OUT_RAG = String.raw`3 chunks, longest 117 characters
'How many days for delivery to Sindh?' -> ['Delivery. Orders inside Punjab arrive ...', 'You can return unworn clothes ...']
'Can I return food items?' -> ['You can return unworn clothes ...', 'Delivery. Orders inside Punjab arrive ...']
answer: There is a 150 rupee fee. | context sent: 3 lines`;
const PY_RELY = String.raw`# 9. Reliability: retries, a backup model, and a cache for repeated questions
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache
rng = random.Random(9)
def flaky(x):
    if rng.random() < 0.3: raise TimeoutError('provider timed out')        # a stand-in model call that fails 30% of the time (made up)
    return 'answer from the main model'
main = RunnableLambda(flaky)
for name, r in (('no retry', main), ('3 tries', main.with_retry(stop_after_attempt=3, wait_exponential_jitter=False)),
                ('3 tries + backup', main.with_retry(stop_after_attempt=3, wait_exponential_jitter=False).with_fallbacks([RunnableLambda(lambda x: 'answer from the backup model')]))):
    got = []
    for i in range(1000):
        try: got.append(r.invoke(i))
        except TimeoutError: got.append(None)
    print(f'{name:16}: answered {sum(g is not None for g in got) / 10:5.1f}%   from backup {sum(g == "answer from the backup model" for g in got)}')
calls = []
class CountingModel(FakeListChatModel):
    def _call(self, *a, **k): calls.append(1); return super()._call(*a, **k)
set_llm_cache(InMemoryCache())
faq = CountingModel(responses=['We deliver across Pakistan.'] * 10)
for q in ['Do you deliver?'] * 5 + ['Do you take JazzCash?']: faq.invoke(q)
set_llm_cache(None)
print(f'6 questions, 2 different: model called {len(calls)} times with a cache')`;
const OUT_RELY = String.raw`no retry        : answered  67.3%   from backup 0
3 tries         : answered  97.9%   from backup 0
3 tries + backup: answered 100.0%   from backup 29
6 questions, 2 different: model called 2 times with a cache`;
const PY_TRACE = String.raw`# 10. Seeing what ran: callbacks count every step; the framework itself adds little time
from langchain_core.callbacks import BaseCallbackHandler
class Counter(BaseCallbackHandler):
    def __init__(self): self.events = {}
    def _add(self, k): self.events[k] = self.events.get(k, 0) + 1
    def on_chat_model_start(self, *a, **k): self._add('model calls')
    def on_tool_start(self, *a, **k): self._add('tool calls')
    def on_chain_start(self, *a, **k): self._add('chain steps')
c = Counter()
script = iter([AIMessage('', tool_calls=[{'name': 'order_status', 'args': {'order_id': 'A17'}, 'id': 'c1'}]), AIMessage('It arrives on Dec 19.')])
create_agent(ScriptedModel(messages=script), tools=[order_status]).invoke({'messages': [HumanMessage('Where is A17?')]}, {'callbacks': [c]})
print('one agent run:', c.events)
steps = [lambda x: x + 1, lambda x: x * 2, lambda x: x - 3]
def plain(x):
    for f in steps: x = f(x)
    return x
lcel = RunnableLambda(steps[0]) | RunnableLambda(steps[1]) | RunnableLambda(steps[2])
for name, f in (('plain Python', plain), ('LCEL chain', lcel.invoke)):
    t = time.perf_counter()
    for i in range(2000): f(i)
    us = (time.perf_counter() - t) / 2000 * 1e6
    print(f'{name:12}: about {us:,.1f} microseconds per call ({"well under" if us < 10_000 else "over"} 10 ms; a model call takes about a second)')`;
const OUT_TRACE = String.raw`one agent run: {'chain steps': 4, 'model calls': 2, 'tool calls': 1}
plain Python: about 0.2 microseconds per call (well under 10 ms; a model call takes about a second)
LCEL chain  : about 421.8 microseconds per call (well under 10 ms; a model call takes about a second)`;
const LCH_PY_PRACTICE = String.raw`# Solutions to the practice exercises (no imports needed).

# P1. A template has the blanks {role}, {language} and {question}. Which blanks are missing from this input?
blanks = {'role', 'language', 'question'}
given = {'role': 'shop assistant', 'question': 'Hi'}
print('P1 missing:', sorted(blanks - set(given)))

# P2. A chain is prompt | model | parser. The model takes 1.2 s; the prompt and parser take 0.4 ms in total.
model_s, rest_s = 1.2, 0.0004
print(f'P2 framework share of the time: {rest_s / (model_s + rest_s):.3%}')

# P3. A model call fails 20% of the time. Chance a call works with 1 try, 2 tries, 3 tries
for n in (1, 2, 3): print(f'P3 tries {n}: {1 - 0.2 ** n:.1%}')

# P4. 1,000 questions a day, 60% are repeats of earlier ones; each model call costs 0.002 dollars
print(f'P4 cost a day without a cache {1000 * 0.002:.2f} dollars, with a cache {400 * 0.002:.2f} dollars')

# P5. An agent answers in 2 model calls and 1 tool call; the limit is 3 model calls. Does a question that needs 3 tool calls finish?
needed_model_calls = 3 + 1                          # one call before each tool call, plus one to write the answer
print(f'P5 needs {needed_model_calls} model calls, limit 3 -> finishes: {needed_model_calls <= 3}')

# P6. a chat keeps 40 turns (80 messages) of about 60 tokens each, plus a 300-token system prompt; the window allows 4,000. How many recent messages fit?
print("P6", (4000 - 300) // 60, "messages, about", (4000 - 300) // 120, "turns")

# P7. time to first token: 0.4 s, then 25 tokens per second for a 200-token answer. When does a streamed reader see text, and when is it done?
print("P7 first text at %.1f s, done at %.1f s (without streaming: nothing until %.1f s)" % (0.4, 0.4 + 200 / 25, 0.4 + 200 / 25))

# P8. every call re-sends all earlier turns: call n sends n turns. Tokens per 10-turn chat at 120 tokens a turn
print("P8", sum(120 * n for n in range(1, 11)), "tokens per chat, vs", 120 * 10, "if nothing were re-sent")`;
const LCH_OUT_PRACTICE = String.raw`P1 missing: ['language']
P2 framework share of the time: 0.033%
P3 tries 1: 80.0%
P3 tries 2: 96.0%
P3 tries 3: 99.2%
P4 cost a day without a cache 2.00 dollars, with a cache 0.80 dollars
P5 needs 4 model calls, limit 3 -> finishes: False
P6 61 messages, about 30 turns
P7 first text at 0.4 s, done at 8.4 s (without streaming: nothing until 8.4 s)
P8 6600 tokens per chat, vs 1200 if nothing were re-sent`;

// ---------------------------------------------------------------- code panel
// toolkit additions, December 2026 (see the header)
const PY_STREAM = String.raw`import asyncio
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
fake = GenericFakeChatModel(messages=iter([AIMessage(content='Your order 4471 ships on Friday.')]))
chunks = [c.content for c in fake.stream('when does my order ship?')]     # tokens as they arrive
print(len(chunks), chunks[:6])
async def collect():
    fake2 = GenericFakeChatModel(messages=iter([AIMessage(content='Refunds take 5 days.')]))
    return [c.content async for c in fake2.astream('refund?')]          # the same, inside async code (FastAPI)
print(asyncio.run(collect()))
history = [SystemMessage('You are a shop assistant.')] + [m for i in range(1, 7) for m in (HumanMessage(f'question {i}'), AIMessage(f'answer {i}'))]
short = trim_messages(history, strategy='last', token_counter=len, max_tokens=5, include_system=True, start_on='human')
print(len(history), '->', [m.content for m in short])
# chat memory: keep each session's messages, trim before every call
# (RunnableWithMessageHistory is deprecated in LangChain 1.x; agents use LangGraph checkpointers, 12 LangGraph)
store = {}
prompt = ChatPromptTemplate.from_messages([('system', 'You are a shop assistant.'), MessagesPlaceholder('history'), ('human', '{question}')])
bot = GenericFakeChatModel(messages=iter([AIMessage(content='Hi Sara!'), AIMessage(content='Your name is Sara.'), AIMessage(content='I do not know your name yet.')]))
def chat(session_id, question):
    past = trim_messages(store.get(session_id, []), strategy='last', token_counter=len, max_tokens=20, start_on='human')
    reply = (prompt | bot).invoke({'history': past, 'question': question})
    store[session_id] = store.get(session_id, []) + [HumanMessage(question), reply]
    return reply.content, len(past)
for sid, q in [('s1', 'I am Sara'), ('s1', 'what is my name?'), ('s2', 'what is my name?')]:
    text, n_past = chat(sid, q)
    print('%s %-17s past messages sent: %d -> %s' % (sid, q, n_past, text))   # replies are scripted; the history is real
print({k: len(v) for k, v in store.items()})`;
const OUT_STREAM = String.raw`11 ['Your', ' ', 'order', ' ', '4471', ' ']
['Refunds', ' ', 'take', ' ', '5', ' ', 'days.']
13 -> ['You are a shop assistant.', 'question 5', 'answer 5', 'question 6', 'answer 6']
s1 I am Sara         past messages sent: 0 -> Hi Sara!
s1 what is my name?  past messages sent: 2 -> Your name is Sara.
s2 what is my name?  past messages sent: 0 -> I do not know your name yet.
{'s1': 4, 's2': 2}`;

const PARTS = [
  ['chat models', PY_MODEL],
  ['prompt templates', PY_PROMPT],
  ['chains with the pipe', PY_CHAIN],
  ['structured output', PY_STRUCT],
  ['tools', PY_TOOLS],
  ['agents', PY_AGENT],
  ['middleware', PY_MIDDLE],
  ['retrieval', PY_RAG],
  ['retries, fallbacks and caching', PY_RELY],
  ['callbacks and overhead', PY_TRACE],
  ['streaming and chat history', PY_STREAM],
  ['practice: solutions', LCH_PY_PRACTICE],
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

const LCH_QA = [
  card('1. What is LangChain, and what problem does it solve?', 'A Python and JavaScript framework that gives one interface to many model providers and building blocks for LLM apps: prompt templates, output parsers, tools, retrievers, agents and middleware. You can switch from one provider to another by changing the model object, while the rest of the chain stays the same. Since version 1.0 the main agent API is create_agent, which runs on LangGraph. The core interfaces live in langchain-core, and each provider has its own package, such as langchain-openai or langchain-anthropic.'),
  card('2. What is a Runnable, and what is LCEL?', 'A Runnable is anything with invoke, batch, stream and their async versions: prompts, models, parsers, retrievers and plain functions wrapped in RunnableLambda. LCEL (the LangChain Expression Language) joins Runnables with the pipe, so prompt | model | parser is itself a Runnable. In step 3 the same chain answered one input with invoke, two with batch, and streamed 11 pieces. RunnableParallel runs several branches on the same input and returns a dictionary.'),
  card('3. Why use prompt templates instead of f-strings?', 'A template lists its blanks, checks they are all filled and builds the right message types. Our template had 4 blanks, and leaving out language raised a KeyError before any model call (step 2). MessagesPlaceholder slots in chat history as real messages, and the same template works with every chat model.'),
  card('4. How do you get structured output, and what if the model does not follow it?', 'Describe the shape with a Pydantic model. with_structured_output uses the provider’s own tool calling or JSON mode where it exists; PydanticOutputParser adds format instructions to the prompt (758 characters in step 4) and validates the reply. Of three replies, one parsed, one failed because quantity was the word two, and one was not JSON at all. Handle failures: retry with the error message, fall back, or ask the user.'),
  card('5. How does LangChain turn a function into a tool?', 'The @tool decorator reads the function’s name, docstring and type hints and builds a JSON schema that is sent to the model. The model only asks for a call; your code runs it. Arguments are validated, so forty for an integer amount was refused with int_parsing (step 5). Write clear docstrings, because the model chooses tools from them.'),
  card('6. What does create_agent do?', 'It runs the agent loop: call the model; if the reply asks for tools, run them and add the results as ToolMessages; call the model again until it answers without tool calls. In step 6 the run was 4 messages: the question, a tool call, the tool result and the answer. It is built on LangGraph, so it supports checkpointers, streaming and interrupts.'),
  card('7. What is middleware in LangChain agents?', 'Code that runs before or after model and tool calls inside the agent loop. Built-in examples include call limits, human-in-the-loop approval, summarising long history, retries and PII redaction. In step 7 a model that kept calling tools was stopped after 3 calls, and a refund paused until a person approved it. Approval needs a checkpointer so the run can resume.'),
  card('8. How do you build RAG with LangChain?', 'Load documents, split them with a text splitter, embed the chunks, store them in a vector store and turn it into a retriever. Then pipe the question through the retriever into a prompt and the model. In step 8 the policy became 3 chunks, the delivery question found the delivery chunk first, and the prompt got the 2 closest chunks. Check the chunks: the heading Returns ended up at the end of the delivery chunk.'),
  card('9. How do you make chains reliable?', 'with_retry retries a step on errors; with_fallbacks switches to a backup step, such as another provider. With a 30% failure rate, no retry answered 67.3%, 3 tries 97.9%, and 3 tries plus a backup 100%, with 29 answers from the backup (step 9). A cache skips repeated questions: 6 questions with 2 different ones needed 2 model calls. Also set time limits and log which path ran.'),
  card('10. How do you see what a chain did, and when would you not use LangChain?', 'Callbacks fire on every step, so you can count, log or trace runs; LangSmith and other tools build on them. One agent run had 4 chain steps, 2 model calls and 1 tool call (step 10). The framework added about 0.4 ms per call in our run, small next to a model call. Skip LangChain for one simple call, where the provider SDK is enough, or when the team wants full control over every request; use it when you need many providers, tools, retrieval or agents quickly.'),
  card('11. How do you stream an LLM answer with LangChain?', 'Call stream (or astream inside async code) on the model or the whole chain; each chunk is a piece of the message as it is generated, which you forward to the client as server-sent events. Every Runnable has invoke, batch, stream and their async versions (step 11).'),
  card('12. How do you give a chatbot memory without overflowing the context?', 'Store messages per session id, trim them with trim_messages by tokens while keeping the system message, summarise older turns, and save each new turn. For agents, use a LangGraph checkpointer with a thread_id; RunnableWithMessageHistory is deprecated in LangChain 1.x (step 11).'),
];

const LCH_PRACTICE_CARDS = [
  card('P1. Templates', 'A template has the blanks role, language and question. The input gives role and question. Which blank is missing, and what happens?'),
  card('P2. Overhead', 'A chain is prompt | model | parser. The model takes 1.2 s and the prompt and parser take 0.4 ms together. What share of the time is the framework?'),
  card('P3. Retries', 'A model call fails 20% of the time, independently each try. What is the chance that it works with 1, 2 and 3 tries?'),
  card('P4. Caching', 'You get 1,000 questions a day and 60% repeat earlier ones. Each model call costs 0.002 dollars. What is the daily cost without and with a cache?'),
  card('P5. Call limits', 'An agent needs one model call before each tool call and one to write the answer. The limit is 3 model calls. Does a question that needs 3 tool calls finish?'),
  card('P6. History budget', 'Messages average 60 tokens, the system prompt is 300 and the budget is 4,000. How many recent messages fit?'),
  card('P7. Streaming speed', 'First token after 0.4 s, then 25 tokens a second for a 200-token answer. When does a streamed reader see text, and when is the answer done?'),
  card('P8. Re-sent history', 'Each turn is 120 tokens and every call re-sends all earlier turns. How many tokens does a 10-turn chat send in total?'),
  card('Say it out loud', 'In one minute: “We call OpenAI directly today. Should we move to LangChain, and what would it give us?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '12-langchain',
  code,
  factsTitle: 'LangChain',
  factsFoot: 'LangChain gives one interface to many chat models and joins prompts, models, parsers, tools and retrievers with the pipe. create_agent runs the tool loop on LangGraph, middleware adds limits and approvals, and retries, fallbacks, caches and callbacks make chains reliable and visible.',
  steps: [
  {
    label: 'Chat models',
    title: 'One interface for every chat model: messages in, a message out',
    kind: 'Concept',
    body: [
      '<strong>LangChain</strong> is a framework for building apps on language models. Its first job is a <strong>common interface</strong>: every chat model, from any provider, takes a list of <strong>messages</strong> and returns an <strong>AIMessage</strong>.',
      'Messages have roles: <strong>SystemMessage</strong> for rules, <strong>HumanMessage</strong> for the user, <strong>AIMessage</strong> for the model and <strong>ToolMessage</strong> for tool results. Our stand-in model answered “Lahore is the capital of Punjab.” as an AIMessage.',
      'Every chat model has the same methods: <strong>invoke</strong> for one call, <strong>batch</strong> for many, <strong>stream</strong> for pieces as they arrive, <strong>ainvoke</strong> for async code, <strong>bind_tools</strong> and <strong>with_structured_output</strong>. Change the provider and the rest of your code stays the same.',
    ],
    example: { title: 'Switching providers', steps: [
      'pip install langchain langchain-openai',
      'model = init_chat_model(provider and model name)',
      'model.invoke(messages) returns an AIMessage',
      'Change the name to switch provider',
    ] },
    note: { title: 'In practice', text: 'The core interfaces live in langchain-core; each provider has its own package, such as langchain-openai, langchain-anthropic or langchain-google-genai. Version 1.0 (October 2025) made create_agent the main agent API and moved old chains to langchain-classic.' },
    plain: [
      { term: 'chat model', means: 'A model that takes messages and returns a message.', everyday: 'A person you text with.', ai: 'LLM wrapper.' },
      { term: 'message role', means: 'Who a message is from: rules, user, model or tool.', everyday: 'The name above a chat bubble.', ai: 'system, user, assistant, tool.' },
      { term: 'provider', means: 'The company or server running the model.', everyday: 'Your mobile network.', ai: 'OpenAI, Anthropic, Ollama.' },
    ],
    lines: part(1),
    facts: [
      { label: 'In', value: 'list of messages' },
      { label: 'Out', value: 'AIMessage', hot: true },
      { label: 'Message roles', value: '4' },
      { label: 'Shared methods', value: '6' },
    ],
    view: () => row(
      table({ title: 'methods every chat model has', cols: ['what it does'],
        rows: [['one call'], ['many inputs at once'], ['pieces as they arrive'], ['async version'], ['let it ask for tools'], ['reply in a fixed shape']], lead: (i) => ['invoke', 'batch', 'stream', 'ainvoke', 'bind_tools', 'with_structured_output'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_MODEL, 'python', 'chat_model.py'), output(OUT_MODEL, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Prompt templates',
    title: 'Prompt templates: fixed wording with named blanks, filled at run time',
    kind: 'Step',
    body: [
      'A <strong>ChatPromptTemplate</strong> is a list of messages with <strong>blanks</strong> in curly braces. You fill the blanks with a dictionary when the chain runs, so the wording lives in one place and the data changes each time.',
      '<strong>MessagesPlaceholder</strong> is a blank for a whole list of messages, such as chat history. Our template had <strong>4 blanks</strong>: role, language, history and question. Filled, it gave a system message, two history messages and the new question.',
      'Leaving out language raised a <strong>KeyError</strong> before any model call. That is cheaper than finding a broken prompt in the model’s answer.',
    ],
    example: { title: 'The shop template', steps: [
      'system: You are a helpful {role}. Reply in {language}.',
      'history: earlier messages go here',
      'human: {question}',
      'format_messages(...) fills the blanks',
    ] },
    note: { title: 'In practice', text: 'Keep templates in code or in a prompt registry with versions, so you can see which prompt produced which answer. Curly braces that should stay literal, such as JSON examples, must be doubled.' },
    plain: [
      { term: 'template', means: 'Text with blanks to fill.', everyday: 'A form letter.', ai: 'ChatPromptTemplate.' },
      { term: 'input variable', means: 'A named blank in the template.', everyday: 'The Dear ___ line.', ai: '{question}.' },
      { term: 'placeholder', means: 'A blank for several messages.', everyday: 'Space to paste a thread.', ai: 'MessagesPlaceholder.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Blanks', value: '4' },
      { label: 'Messages built', value: '4' },
      { label: 'History messages', value: '2' },
      { label: 'Missing language', value: 'KeyError', hot: true },
    ],
    view: () => row(
      table({ title: 'blanks in the template', cols: ['kind', 'value given'],
        rows: [['text', 'shop assistant'], ['text', 'missing'], ['messages', '2 messages'], ['text', 'Do you deliver to Multan?']], lead: (i) => ['role', 'language', 'history', 'question'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_PROMPT, 'python', 'prompts.py'), output(OUT_PROMPT, { title: 'Output', tone: (i) => (i === 5 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Chains and LCEL',
    title: 'Chains with the pipe: prompt | model | parser, and every chain can invoke, batch and stream',
    kind: 'Step',
    body: [
      'Prompts, models, parsers, retrievers and wrapped functions are all <strong>Runnables</strong>. The pipe joins them: <strong>prompt | model | StrOutputParser()</strong> fills the prompt, calls the model and turns the AIMessage into plain text. This is <strong>LCEL</strong>, the LangChain Expression Language.',
      'The joined chain is a Runnable too, so it has the same methods. <strong>invoke</strong> gave “Handmade Leather Wallet”, <strong>batch</strong> answered two inputs, and <strong>stream</strong> returned the reply in <strong>11 pieces</strong>, ready to show as they arrive.',
      '<strong>RunnableParallel</strong> sends one input to several branches and returns a dictionary. Ours wrote a title and counted the words in the item at the same time. <strong>RunnableLambda</strong> turns any function into a step.',
    ],
    example: { title: 'Reading a chain', steps: [
      'input: a dictionary of blanks',
      'prompt: messages',
      'model: an AIMessage',
      'parser: a string',
    ] },
    note: { title: 'In practice', text: 'Streaming matters for chat apps: users see the first words in a fraction of a second instead of waiting for the full reply. A chain streams when its last steps can pass pieces through, as a string parser does.' },
    plain: [
      { term: 'Runnable', means: 'A step with invoke, batch and stream.', everyday: 'A machine on a production line.', ai: 'LangChain building block.' },
      { term: 'LCEL', means: 'Joining steps with the pipe.', everyday: 'Connecting pipes end to end.', ai: 'prompt | model | parser.' },
      { term: 'output parser', means: 'Turns the model’s reply into data.', everyday: 'Reading a receipt into a sheet.', ai: 'StrOutputParser.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Chain steps', value: '3' },
      { label: 'batch', value: '2 answers' },
      { label: 'stream', value: '11 pieces', hot: true },
      { label: 'parallel', value: 'title + words' },
    ],
    view: () => row(
      table({ title: 'one chain, four ways to run it', cols: ['result'],
        rows: [['Handmade Leather Wallet'], ['2 titles'], ['11 pieces'], ['title and word count']], lead: (i) => ['invoke', 'batch', 'stream', 'RunnableParallel'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_CHAIN, 'python', 'chains.py'), output(OUT_CHAIN, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Structured output',
    title: 'Structured output: describe the shape, parse the reply, and handle replies that do not fit',
    kind: 'Step',
    body: [
      'Apps need data, not prose. Describe the shape as a <strong>Pydantic</strong> model, here an Order with item, quantity and city. <strong>PydanticOutputParser</strong> adds format instructions to the prompt (<strong>758 characters</strong>) and checks the reply against the shape.',
      'Of three replies, the first parsed into an Order. The second was refused because quantity was the word <strong>two</strong>, not a number. The third was not JSON at all. Without a check, both bad replies would have reached your database.',
      'With a model that supports it, <strong>with_structured_output(Order)</strong> uses the provider’s tool calling or JSON mode and is more reliable than instructions alone. Either way, plan what happens on a failure: retry with the error message, fall back, or ask the user.',
    ],
    example: { title: 'Handling a refusal', steps: [
      'Parse the reply',
      'On failure, send the error back to the model',
      'Allow one or two retries',
      'Then fall back or ask the user',
    ] },
    note: { title: 'In practice', text: 'Field descriptions are sent to the model, so write them for the model: “delivery city” is clearer than “city”. Keep the shape small and flat; deep nesting causes more failures.' },
    plain: [
      { term: 'schema', means: 'The shape the data must have.', everyday: 'The columns of a form.', ai: 'Pydantic model.' },
      { term: 'validation', means: 'Checking data fits the shape.', everyday: 'A clerk checking a form.', ai: 'Pydantic checks types.' },
      { term: 'structured output', means: 'A reply in a fixed shape.', everyday: 'A filled form, not a letter.', ai: 'with_structured_output.' },
    ],
    lines: part(4),
    facts: [
      { label: 'Instructions added', value: '758 characters' },
      { label: 'Parsed', value: '1 of 3', hot: true },
      { label: 'quantity: two', value: 'refused' },
      { label: 'Plain sentence', value: 'refused' },
    ],
    view: () => row(
      table({ title: 'three replies from the model', cols: ['result'],
        rows: [['parsed'], ['refused: quantity not a number'], ['refused: not JSON']], lead: (i) => ['quantity 2', 'quantity “two”', 'Sure! 2 lawn suits…'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_STRUCT, 'python', 'structured.py'), output(OUT_STRUCT, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : i >= 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Tools',
    title: 'Tools: a typed function with a docstring becomes a tool the model can call',
    kind: 'Step',
    body: [
      'The <strong>@tool</strong> decorator turns a Python function into a tool. LangChain takes the <strong>name</strong>, the <strong>docstring</strong> as the description, and the <strong>type hints</strong> as a JSON schema, and sends them to the model with bind_tools.',
      'Our refund tool’s schema has order_id as a string and amount as an integer, both required. Run directly, it returned “refunded 40 dollars for A17”. Called with amount “forty”, it was refused with <strong>int_parsing</strong> before the function ran.',
      'The model never runs a tool. It only asks, and your code decides whether to run it. Keep tools small, name them clearly and check permissions inside them.',
    ],
    example: { title: 'What the model sees', steps: [
      'name: refund',
      'description: Refund an amount in dollars for an order.',
      'order_id: string, required',
      'amount: integer, required',
    ] },
    note: { title: 'In practice', text: 'The model chooses tools from their names and descriptions, so most tool bugs are description bugs. 11 Tool Calling and 11 Function Calling cover the protocol; here LangChain writes the schema for you.' },
    plain: [
      { term: 'tool', means: 'A function the model may ask to run.', everyday: 'A phone number on a fridge.', ai: '@tool.' },
      { term: 'docstring', means: 'The text under a function’s first line.', everyday: 'A label on a switch.', ai: 'Tool description.' },
      { term: 'args schema', means: 'The typed inputs of a tool.', everyday: 'The fields on an order form.', ai: 'JSON schema.' },
    ],
    lines: part(5),
    facts: [
      { label: 'order_id', value: 'string' },
      { label: 'amount', value: 'integer' },
      { label: 'Run with 40', value: 'refunded' },
      { label: 'Run with forty', value: 'int_parsing', hot: true },
    ],
    view: () => row(
      table({ title: 'the refund tool', cols: ['type', 'required'],
        rows: [['string', 'yes'], ['integer', 'yes']], lead: (i) => ['order_id', 'amount'][i] }),
      col(codeBox(PY_TOOLS, 'python', 'tools.py'), output(OUT_TOOLS, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Agents',
    title: 'An agent: the model asks for tools, LangChain runs them and loops until there is an answer',
    kind: 'Step',
    body: [
      '<strong>create_agent</strong> takes a model, tools and a system prompt and runs the <strong>agent loop</strong>: call the model; if the reply asks for tools, run them and add the results; call the model again; stop when a reply has no tool calls.',
      'Our run had <strong>4 messages</strong>: the question, the model asking for order_status with order A17, the <strong>ToolMessage</strong> “shipped on Dec 16, arriving Dec 19”, and the final answer built from it.',
      'The agent is built on <strong>LangGraph</strong>, so the same object supports streaming, a checkpointer for memory between turns, and pausing for a person. Use it when the steps depend on the question; use a plain chain when they do not.',
    ],
    example: { title: 'The loop', steps: [
      'Model: call order_status(A17)',
      'LangChain runs the tool',
      'Tool result goes back as a ToolMessage',
      'Model: writes the answer, no more tool calls',
    ] },
    note: { title: 'In practice', text: 'Before version 1.0 this was create_react_agent in LangGraph and AgentExecutor in LangChain; older tutorials still use them. New code should use create_agent from langchain.agents.' },
    plain: [
      { term: 'agent', means: 'A model that chooses tools in a loop.', everyday: 'An assistant who makes calls until done.', ai: 'create_agent.' },
      { term: 'tool call', means: 'The model’s request to run a tool.', everyday: 'Asking a colleague to check stock.', ai: 'tool_calls on an AIMessage.' },
      { term: 'ToolMessage', means: 'A tool’s result sent back to the model.', everyday: 'The colleague’s answer.', ai: 'role tool.' },
    ],
    lines: part(6),
    facts: [
      { label: 'Messages', value: '4' },
      { label: 'Model calls', value: '2' },
      { label: 'Tool calls', value: '1', hot: true },
      { label: 'Stops when', value: 'no tool calls' },
    ],
    view: () => row(
      table({ title: 'one agent run', cols: ['content'],
        rows: [['Where is my order A17?'], ['call order_status(A17)'], ['shipped on Dec 16, arriving Dec 19'], ['answer for the customer']], lead: (i) => ['HumanMessage', 'AIMessage', 'ToolMessage', 'AIMessage'][i], rowTone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') }),
      col(codeBox(PY_AGENT, 'python', 'agent.py'), output(OUT_AGENT, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Middleware',
    title: 'Middleware: limits and approvals wrapped around the agent loop',
    kind: 'Step',
    body: [
      '<strong>Middleware</strong> is code that runs before or after each model or tool call inside the agent loop. You add it as a list when you create the agent, instead of rewriting the loop.',
      '<strong>ModelCallLimitMiddleware</strong> with a run limit of 3 stopped a model that kept calling tools after <strong>3 tool calls</strong>. <strong>HumanInTheLoopMiddleware</strong> paused before the refund tool and showed the request: refund 40 dollars for A17, with the choices approve, edit, reject or respond.',
      'After the approval, the run <strong>resumed</strong> from where it paused, ran the refund and answered. Pausing needs a <strong>checkpointer</strong> (InMemorySaver here, a database in production) and a thread id, so the run can be found again.',
    ],
    example: { title: 'Common middleware', steps: [
      'Call limits for model and tool calls',
      'Human approval before risky tools',
      'Summarising long history',
      'Retries and removing personal data',
    ] },
    note: { title: 'In practice', text: 'Approval often waits minutes or hours, so save the run in a real checkpointer such as Postgres. 11 Agent Orchestration explains why pauses, checkpoints and limits matter; middleware is how LangChain provides them.' },
    plain: [
      { term: 'middleware', means: 'Code around each step of the loop.', everyday: 'A security check at each door.', ai: 'Agent hooks.' },
      { term: 'interrupt', means: 'Pausing a run to wait for input.', everyday: 'Waiting for a manager to sign.', ai: '__interrupt__.' },
      { term: 'resume', means: 'Continuing a paused run.', everyday: 'Picking up after the signature.', ai: 'Command(resume=...).' },
    ],
    lines: part(7),
    facts: [
      { label: 'Call limit', value: '3' },
      { label: 'Looping model', value: 'stopped', hot: true },
      { label: 'Refund', value: 'paused for approval' },
      { label: 'After approve', value: 'refunded 40' },
    ],
    view: () => row(
      table({ title: 'what the middleware did', cols: ['result'],
        rows: [['stopped after 3 tool calls'], ['paused before refund'], ['refund ran, answer sent']], lead: (i) => ['call limit', 'approval', 'after approve'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : 'keep') }),
      col(codeBox(PY_MIDDLE, 'python', 'middleware.py'), output(OUT_MIDDLE, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i === 1 ? 'hot' : 'keep') })),
    ),
  },
  {
    label: 'Retrieval',
    title: 'Retrieval: split documents, embed them, search, and put the best chunks into the prompt',
    kind: 'Step',
    body: [
      'RAG in LangChain is a chain of parts with the same interface. A <strong>text splitter</strong> cuts documents into chunks, an <strong>embedding model</strong> turns them into vectors, a <strong>vector store</strong> keeps them, and <strong>as_retriever</strong> makes a Runnable that returns the closest chunks.',
      'Our shop policy became <strong>3 chunks</strong>. “How many days for delivery to Sindh?” found the delivery chunk first, and “Can I return food items?” found the returns chunk first. Look closely: the heading Returns ended up at the <strong>end</strong> of the delivery chunk, a common splitting mistake.',
      'The RAG chain sends the question to the retriever and, at the same time, straight through with <strong>RunnablePassthrough</strong>. The prompt got the <strong>2 closest chunks</strong> as context, and the scripted model answered “There is a 150 rupee fee.”',
    ],
    example: { title: 'The RAG chain', steps: [
      'question goes to the retriever and passes through',
      'retriever: 2 closest chunks',
      'prompt: context and question',
      'model and parser: the answer',
    ] },
    note: { title: 'In practice', text: 'Swap the stand-in embeddings for a real model and InMemoryVectorStore for Chroma, pgvector, Pinecone or another store; the chain stays the same. Section 10 RAG Systems covers chunking, retrieval and evaluation in depth.' },
    plain: [
      { term: 'text splitter', means: 'Cuts documents into chunks.', everyday: 'Cutting a book into pages.', ai: 'RecursiveCharacterTextSplitter.' },
      { term: 'retriever', means: 'Returns the chunks closest to a question.', everyday: 'A librarian fetching pages.', ai: 'as_retriever().' },
      { term: 'passthrough', means: 'Sends the input on unchanged.', everyday: 'A copy of the question for the expert.', ai: 'RunnablePassthrough.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Chunks', value: '3' },
      { label: 'Chunks per question', value: '2' },
      { label: 'Right chunk first', value: '2 of 2', hot: true },
      { label: 'Chunks in the prompt', value: '2' },
    ],
    view: () => row(
      table({ title: 'top chunk for each question', cols: ['first chunk found'],
        rows: [['delivery'], ['returns']], lead: (i) => ['delivery to Sindh?', 'return food items?'][i], rowTone: () => 'keep' }),
      col(codeBox(PY_RAG, 'python', 'rag.py'), output(OUT_RAG, { title: 'Output', tone: (i) => (i === 1 || i === 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Reliability',
    title: 'Reliability: retries, a backup model, and a cache for repeated questions',
    kind: 'Step',
    body: [
      'Model calls fail: time-outs, rate limits, outages. Every Runnable has <strong>with_retry</strong> to try again on errors and <strong>with_fallbacks</strong> to switch to a backup, such as another provider or a smaller model.',
      'With a stand-in model that failed <strong>30%</strong> of the time, over 1,000 calls: no retry answered <strong>67.3%</strong>, 3 tries <strong>97.9%</strong>, and 3 tries plus a backup <strong>100%</strong>, with 29 answers from the backup.',
      'A <strong>cache</strong> stores answers by prompt. With set_llm_cache, 6 questions of which only 2 were different needed <strong>2 model calls</strong>. Exact-match caches help with repeated FAQ questions; a semantic cache also matches questions worded differently.',
    ],
    example: { title: 'A reliable call', steps: [
      'Time limit on each call',
      'Retry with backoff on time-outs and rate limits',
      'Fall back to another provider',
      'Cache repeated questions',
    ] },
    note: { title: 'In practice', text: 'Only retry errors that can pass, such as time-outs and rate limits; a bad request fails every time. Log when the backup answers, because a silent fallback can hide an outage or a drop in quality.' },
    plain: [
      { term: 'retry', means: 'Trying the same call again.', everyday: 'Redialling a busy number.', ai: 'with_retry.' },
      { term: 'fallback', means: 'A backup used when the main one fails.', everyday: 'A second shop when the first is closed.', ai: 'with_fallbacks.' },
      { term: 'cache', means: 'Saved answers reused for the same question.', everyday: 'A note of answers you gave before.', ai: 'set_llm_cache.' },
    ],
    lines: part(9),
    facts: [
      { label: 'No retry', value: '67.3%' },
      { label: '3 tries', value: '97.9%' },
      { label: '3 tries + backup', value: '100%', hot: true },
      { label: 'Model calls with cache', value: '2 of 6' },
    ],
    view: () => row(
      table({ title: '1,000 calls, 30% failure rate', cols: ['answered', 'from backup'],
        rows: [['67.3%', '0'], ['97.9%', '0'], ['100%', '29']], lead: (i) => ['no retry', '3 tries', '3 tries and a backup'][i], rowTone: (i) => (i === 0 ? 'drop' : i === 2 ? 'keep' : '') }),
      col(codeBox(PY_RELY, 'python', 'reliability.py'), output(OUT_RELY, { title: 'Output', tone: (i) => (i === 0 ? 'drop' : i >= 2 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Seeing what ran',
    title: 'Seeing what ran: callbacks count every step, and the framework adds little time',
    kind: 'Step',
    body: [
      '<strong>Callbacks</strong> are functions LangChain calls when a step starts, ends or fails. Pass a handler in the config and it sees every model call, tool call and chain step, including those inside an agent.',
      'Our counter saw one agent run as <strong>4 chain steps</strong>, <strong>2 model calls</strong> and <strong>1 tool call</strong>. Tracing tools such as <strong>LangSmith</strong> use the same hooks to record inputs, outputs, tokens and timings for every run.',
      'The framework itself is cheap: a three-step LCEL chain took about <strong>0.4 ms</strong> per call in our run, against 0.2 microseconds for plain Python. Next to a model call of about a second, that is a tiny share. The real cost is extra layers to learn and debug, so read the trace when something goes wrong.',
    ],
    example: { title: 'When to use LangChain', steps: [
      'One simple call: the provider SDK is enough',
      'Many providers or a planned switch: yes',
      'Tools, RAG or agents quickly: yes',
      'Full control of every request: plain code',
    ] },
    note: { title: 'Interview tip', text: 'Tie it together: one model interface, templates, LCEL chains, structured output with a failure plan, tools with schemas, create_agent with middleware for limits and approvals, RAG from the same parts, retries, fallbacks and caches, and traces for every run.' },
    plain: [
      { term: 'callback', means: 'A function called when something happens.', everyday: 'A doorbell.', ai: 'BaseCallbackHandler.' },
      { term: 'trace', means: 'A record of every step in a run.', everyday: 'A parcel tracking history.', ai: 'LangSmith run.' },
      { term: 'overhead', means: 'Extra time the framework adds.', everyday: 'Time spent filling the form.', ai: 'Under a millisecond.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Chain steps', value: '4' },
      { label: 'Model calls', value: '2' },
      { label: 'Tool calls', value: '1' },
      { label: 'LCEL overhead', value: 'about 0.4 ms', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'one agent run, counted by a callback', cols: ['count'],
          rows: [['4'], ['2'], ['1']], lead: (i) => ['chain steps', 'model calls', 'tool calls'][i] }),
        callout('Use one model interface and templates, join steps with the pipe, parse output into a schema with a plan for failures, give tools clear schemas, run agents with create_agent and middleware, build RAG from the same parts, add retries, fallbacks and caches, and trace every run.', 'hot'),
      ),
      col(codeBox(PY_TRACE, 'python', 'callbacks.py'), output(OUT_TRACE, { title: 'Output', tone: (i) => (i === 0 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Streaming & memory',
    title: 'Streaming tokens, and keeping chat history within the window',
    kind: 'Toolkit',
    body: [
      '<code>model.stream(…)</code> yields the answer in pieces as the model writes it: 11 chunks for “Your order 4471 ships on Friday.” Inside async code such as a FastAPI endpoint, use <code>astream</code> with <code>async for</code>. Every Runnable, chains included, has stream, astream, batch and abatch as well as invoke (step 3).',
      'A chat model remembers nothing between calls; you send the history each time. <code>trim_messages</code> keeps it within budget: from 13 messages it kept the system message plus the last 2 turns, starting on a human message so a reply never appears without its question.',
      'Keep one history per session id. Session s1 sent 2 earlier messages with its second question; session s2 sent none. The replies here are scripted by the fake model; the history handling is real. In LangChain 1.x, RunnableWithMessageHistory is deprecated, and agents keep memory with LangGraph checkpointers and a thread_id (12 LangGraph).',
    ],
    example: { title: 'A chat endpoint', steps: [
      'Load the session’s messages by id.',
      'Trim to the budget, keeping the system message.',
      'astream the reply to the browser (14 Streaming Responses).',
      'Save the question and the full reply to the session.',
    ] },
    note: { title: 'Watch out', text: 'Cost grows with every turn, because the whole history is sent again each time (practice 8). Trim by tokens, summarise old turns (11 Agent Memory), and never let one user’s session id read another user’s history.' },
    plain: [
      { term: 'stream / astream', means: 'Get the answer in pieces as it is written.', everyday: 'Reading a live text message as it is typed.', ai: 'Faster first words.' },
      { term: 'trim_messages', means: 'Cut history to a budget by tokens or count.', everyday: 'Keeping only the last few pages of notes.', ai: 'Fits the context window.' },
      { term: 'session id', means: 'The key that separates conversations.', everyday: 'A ticket number at a counter.', ai: 'thread_id in LangGraph.' },
    ],
    lines: part(11),
    facts: [
      { label: 'Streamed chunks', value: '11' },
      { label: 'History', value: '13 → 5 messages', hot: true },
      { label: 's1, 2nd question', value: '2 past messages sent' },
      { label: 's2', value: '0 past messages' },
    ],
    view: () => row(
      table({ title: 'trim_messages, last, budget 5', cols: ['kept'], lead: (i) => ['system', 'question 5', 'answer 5', 'question 6', 'answer 6'][i],
        rows: [['always'], ['yes'], ['yes'], ['yes'], ['yes']], rowTone: (i) => (i === 0 ? 'hot' : 'keep') }),
      col(codeBox(PY_STREAM, 'python', 'stream_memory.py'), output(OUT_STREAM, { title: 'Output', tone: (i) => (i === 2 ? 'hot' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Twelve questions interviewers ask about LangChain',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 6 and 9 come up most: Runnables and LCEL, structured output and what happens when it fails, the agent loop, and retries with fallbacks. Be ready to say when you would not use LangChain.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe one app you would build with it: which provider package, the prompt template, the schema for structured output, the tools and their checks, middleware for limits and approvals, the retriever, retry and fallback settings, and how you trace runs.' },
    view: () => row(col(...LCH_QA.slice(0, 6)), col(...LCH_QA.slice(6))),
  },
  {
    label: 'Practice',
    title: 'Eight exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 12 of the code panel), which need no imports.',
      'Exercise 1 is templates; 2 is framework overhead; 3 is retries; 4 is caching; 5 is call limits; 6 is history budget; 7 is streaming; 8 is re-sent history.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P8 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Rebuild a feature from your own work with LangChain, such as a WhatsApp order assistant: a template for the shop’s tone, an Order schema with structured output, tools for stock and delivery status, create_agent with a call limit and approval before refunds, a retriever over the shop policy, a fallback provider, and a callback that logs each run to MongoDB.' },
    lines: part(12),
    view: () => row(
      col(...LCH_PRACTICE_CARDS),
      col(
        codeBox(LCH_PY_PRACTICE, 'python', 'practice.py'),
        output(LCH_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
