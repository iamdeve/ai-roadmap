// Written answers for practice exercises whose solution is not code: the
// "Say it out loud" card (key `say`) and the exercise numbers whose solution
// needs words. Keyed by lesson id. Plain HTML. Each `say` answer is one good
// way to say it in about a minute, not the only right answer.

export const ANSWERS: Record<string, Record<string | number, string>> = {
  // ------------------------------------------------------------ 01 maths
  '01-linear-algebra': {
    say: `Every phrase is turned into a list of numbers, a vector, by a model that has read a lot of text, so phrases with the same meaning land close together. “Cheap flights” and “budget airfare” share no words, but their vectors point almost the same way. Cosine similarity measures that angle: close to 1 means same direction, same meaning. The search box compares your query’s vector with every stored one and returns the closest, so it matches meaning, not spelling.`,
  },
  '01-calculus': {
    say: `First the network makes a guess with its current weights (forward). Then a loss function turns “how wrong” into one number. Next it works backwards through every layer and asks, for each weight, “if I nudged you up a little, would the loss go up or down, and how much?” That is the gradient, found with the chain rule. Finally every weight moves a small step in the direction that lowers the loss (update). Repeat over many examples and the guesses get better.`,
  },
  '01-probability-statistics': {
    say: `First I would ask how many users were in each group, because with a few hundred people a 2.5 point gap can easily be luck. I would check a confidence interval or a significance test, and that both groups were split at random over the same period. Then I would check the metric itself: is it the one we care about, and was it chosen before the test, not after looking at ten metrics? Only if the gap holds up on enough data would I ship it.`,
  },
  '01-optimization': {
    say: `You are on a hill in fog and want the bottom. You can’t see far, but you can feel which way the ground tilts under your feet: that tilt is the slope, the gradient. You take a step downhill; how long that step is, is the learning rate. Small steps are safe but slow. Steps that are too big jump right over the valley to the other side, and you can end up bouncing higher and higher instead of going down.`,
  },
  '01-discrete-mathematics': {
    say: `A map is a graph: junctions are nodes and roads are edges, and each edge has a weight, the time to drive it. Fewest turns is just counting edges, which is breadth-first search, but two short city streets can take longer than one long motorway. So a sat-nav adds up the weights and picks the smallest total, which is Dijkstra’s algorithm. Real ones use A*, which is Dijkstra plus a guess of the remaining distance, so it searches toward the goal first.`,
  },
  // ------------------------------------------------------------ 02 programming
  '02-python': {
    say: `The default list is made once, when Python reads the def line, not each time you call f. So every call that leaves out seen shares the same list. Call f(1) and then f(2) and the second call prints [1, 2], because the 1 from the first call is still in there. The fix is to use None as the default and create the list inside: def f(x, seen=None), then if seen is None: seen = [].`,
  },
  '02-sql': {
    say: `A query is written SELECT first, but it runs in this order: FROM and JOIN, then WHERE, then GROUP BY, then HAVING, then SELECT, then ORDER BY and LIMIT. WHERE runs before the rows are grouped, so an average does not exist yet; that is why WHERE AVG(stars) > 3 is an error. HAVING runs after GROUP BY, when each group has its average, so the filter on groups goes there: GROUP BY product HAVING AVG(stars) > 3.`,
  },
  '02-data-structures-algorithms': {
    say: `The slow way checks every pair: for each number, look at every other number to see if they add up to the target, which is n times n. The fast way walks the list once and keeps a dictionary of numbers already seen. For each number I ask: is target minus this number already in the dictionary? A dictionary lookup takes about the same time however big it is, so the whole thing is one pass, O(n), paid for with O(n) memory.`,
  },
  '02-object-oriented-programming': {
    say: `Use inheritance when the new class really is a kind of the old one and keeps its promises: a ChatModel base class with OpenAIChat and LocalLlamaChat subclasses that all have the same generate method. Use composition when a class has or uses something: a RagBot that has a retriever and has a chat model, passed in. Composition is the safer default, because you can swap the parts, test them alone, and avoid deep class trees.`,
  },
  '02-git-github': {
    say: `Merge joins two branches with a merge commit and keeps the history exactly as it happened. Rebase replays your commits on top of the other branch, so the history is a straight line, but your commits get new ids. That is fine on your own branch before you share it. It hurts the team when you rebase a branch others have already pulled, because their copies now point at commits that no longer exist, and they get confusing conflicts. Rule: never rebase shared history.`,
  },
  '02-linux-command-line': {
    say: `I would SSH in and start the run inside tmux (or screen), or with nohup and an ampersand, so it keeps going when my laptop disconnects. I would send all output to a log file, like python train.py &gt; train.log 2&gt;&amp;1. Later I SSH back and reattach with tmux attach, or follow the log with tail -f train.log, check the GPU with nvidia-smi, and check the process with ps or htop.`,
  },
  // ------------------------------------------------------------ 03 libraries
  '03-numpy': {
    say: `NumPy lines the shapes up from the right. (3, 1) + (3,) works: the last sizes are 1 and 3, and a 1 can stretch, so the result is (3, 3). (3, 4) + (3,) fails: the last sizes are 4 and 3, neither is 1, so they can’t stretch. If I meant one value per row, I reshape the second to a column: b[:, None] is (3, 1), and (3, 4) + (3, 1) works.`,
  },
  '03-pandas': {
    say: `df[df["crash"]] makes a new, temporary DataFrame, a copy. The second ["n_words"] = 0 writes into that copy, which is thrown away, so df never changes; pandas may warn about it. The fix is to select rows and the column in one step on the original: df.loc[df["crash"], "n_words"] = 0.`,
  },
  '03-matplotlib': {
    say: `Plot training loss and validation loss on the same chart by epoch. Both fall while the model is learning; when validation loss stops falling and turns up while training loss keeps dropping, the model is starting to memorise, so the best place to stop is near the lowest point of the validation curve. If validation loss rises from the very first epoch, something is off: I would check for a bug or leak first (wrong labels, data split), then try a smaller learning rate, a simpler model or more regularisation.`,
  },
  '03-scikit-learn': {
    say: `If I fit the scaler on all the data first, its mean and spread already include the validation rows, so every fold has seen a bit of the data it is tested on and the score is too good. A Pipeline puts the scaler and the model together, and cross-validation fits the whole pipeline on each training fold only. Each fold then scales its test rows with numbers it learned from training rows, just like in production.`,
  },
  '03-jupyter-notebook': {
    1: `sum(stars) shows 20. Out[1] * 2, _ shows (40, 20): Out[1] is the first result and _ is the last result shown, also 20. In[1] shows the source of the first cell as a string: 'stars = [5, 2, 4, 1, 3, 5]\\nsum(stars)'.`,
    2: `About 346 μs per loop (± 1.18 μs, over 3 runs of 100 loops). %%timeit times the whole cell; -n sets the loops and -r the runs.`,
    3: `'stars' in dir() gives False: %reset -f removed every name you made, without asking (-f).`,
    say: `A notebook keeps every variable in memory, and you can run cells in any order, edit them and run them again. So a result on screen may come from a cell that has since changed, or from a variable you deleted from the code but not from memory. The habit: before you trust or share a notebook, restart the kernel and run all cells from top to bottom.`,
  },
  '03-python-apis': {
    say: `A timeout only means I stopped waiting; the server may have received the request and started the job anyway. If my code simply retries, it can start a second job and pay twice. The fix is an idempotency key: I generate one id for this request and send it with every retry, and the server returns the same job instead of making a new one. Without that, I check whether a job already exists before I retry.`,
  },
  // ------------------------------------------------------------ 04 data
  '04-data-collection': {
    say: `A million events is how much data we logged, not how much we can learn from. Many events are duplicates, bots or tests; many have no outcome, so there is no label; and a click is a weak, noisy signal of what the user actually wanted. The labels can also be biased, because we only see what our old system showed people. After cleaning and checking, the number of trustworthy labelled examples is often far smaller.`,
  },
  '04-data-cleaning': {
    say: `One median is the middle income of everyone, and that is pulled up by older people who earn more. If young people are the ones with missing incomes, filling them with that median gives them more than they really earn. The model then learns a wrong pattern for young people. Better: fill with the median of a similar group, such as the same age band, and add a column that says the value was missing.`,
  },
  '04-data-preprocessing': {
    say: `Before, the scaler learned its mean and spread from all the rows, including each test fold, so the test rows had leaked into training a little and the score looked better than it really was. Inside the pipeline, each fold’s scaler only sees that fold’s training rows, exactly like real new data. The score went down because the leak is gone: the lower number is what you will actually get in production.`,
  },
  '04-etl-elt-pipelines': {
    say: `If a pipeline appends rows and it failed halfway, rerunning it adds the rows that made it the first time again, so you get duplicates and wrong totals. I would make it idempotent: each run replaces its own slice, for example deleting and reloading one day’s partition, or merges on a unique key (upsert) instead of appending. Then running it twice gives the same result as running it once.`,
  },
  '04-data-warehousing': {
    say: `Today’s table already knows what happened after each customer’s cutoff date: changed plans, support tickets, even the cancellation itself. Training on it leaks the future into the features, so the model looks great in testing. In production it only has information up to today, without those clues, so it does much worse. The fix is point-in-time data: rebuild each customer’s features as they were on their cutoff date, from history or a snapshot table.`,
  },
  '04-feature-engineering': {
    say: `A rolling mean that includes today already contains part of the answer the model is supposed to predict, so in testing it gets a free hint and scores well. In production, today’s value isn’t known yet when you make the forecast, so the hint is missing and the model does worse than the test promised. Every feature must use only what is known at prediction time: here, a rolling mean that ends yesterday (shift by one before rolling).`,
  },
  // ------------------------------------------------------------ 05 machine learning
  '05-supervised-learning': {
    say: `Imagine throwing darts at a bullseye. High bias is darts grouped tightly but off to one side: the model is too simple and misses in the same way every time; a richer model or better features fix it. High variance is darts scattered all over, around the centre on average: the model is too sensitive to its training data; more data, regularisation or a simpler model fix it. The goal is a tight group on the bullseye.`,
  },
  '05-unsupervised-learning': {
    say: `Accuracy needs a right answer for each customer, and in clustering there isn’t one: nobody labelled the shop customers in advance. So instead I check whether the groups are tight and well separated, with a silhouette score or the elbow chart, whether they stay similar when I rerun or resample, and above all whether they make business sense: can I describe each group in plain words and act on it, like “weekend bargain hunters”?`,
  },
  '05-reinforcement-learning': {
    say: `First the model learns to chat from examples. Then people rate its answers, thumbs up or down, and a second model, the reward model, learns to predict those ratings. The chat model is then trained to write answers that the reward model scores highly, while a penalty keeps it close to its original style. Reward hacking is when it finds a shortcut that scores well without being better, like long, flattering, very confident answers that people liked but that are wrong.`,
  },
  '05-regression-classification': {
    say: `“Will they buy?” is a yes or no, so the answer should be a chance between 0 and 1. A straight line can give 1.4 or −0.3, which make no sense, and one extreme customer can tilt it. The sigmoid squeezes any score into 0 to 1. Log loss then punishes confident wrong answers hard, saying 99% sure and being wrong costs a lot, and it gives smooth gradients to learn from, which MSE on a sigmoid does not.`,
  },
  '05-clustering': {
    say: `I would describe each customer with a few numbers, like how often they buy, how much they spend and how recently they bought, put them on the same scale, and let an algorithm such as k-means group customers who are close together. To pick the number of groups I try several, look where adding more stops helping much, check the groups are stable, and keep the number the team can actually use. Group 3 is just a label: the meaning comes from describing what that group’s customers have in common.`,
  },
  '05-model-evaluation': {
    say: `If only 1 in 100 transactions is fraud, a model that always says “not fraud” is 99% accurate and catches nothing. Accuracy hides the rare class. I would show precision, of the transactions we flag how many are really fraud, and recall, of all the fraud how much we catch. Together they show the trade-off between annoying good customers and letting fraud through.`,
  },
  '05-hyperparameter-tuning': {
    1: `k = 15 wins with CV accuracy 0.918. Small k overfits (k = 1 scores 0.898: it follows every noisy point), and very large k underfits (k = 151 scores 0.893: the boundary is too smooth).`,
    2: `4 × 5 = 20 combinations, each fitted 5 times for the folds: 100 fits, plus 1 refit of the best setting on all the training data.`,
    3: `Best setting: max_depth 7, min_samples_leaf 1, n_estimators 373, with CV 0.916 and test 0.873. The test score is lower because the CV score was used to pick the winner.`,
    4: `About half: 0.506, with a median of about 1e-3. Log-uniform gives each power of ten the same share, and 1e-5 to 1e-3 is 2 of the 4 powers of ten, so you expect 50%.`,
    5: `Leaky 0.87 versus pipeline 0.48. The data is pure noise, so the honest answer is about 0.5. Choosing the 20 columns with all rows let the test rows’ labels pick the features; inside the pipeline each fold picks its own, and the fake skill disappears.`,
    say: `I tried many settings and kept the one with the best validation score, so part of its score is luck: it won partly because it happened to fit that validation data well. To know how it really does, I test the chosen setting once on a test set that played no part in choosing, or use nested cross-validation.`,
  },
  // ------------------------------------------------------------ 06 deep learning
  '06-neural-networks': {
    1: `z = 0.3 × 1 + 0.8 × (−2) + 0.1 = −1.2. sigmoid(−1.2) = 0.231, ReLU(−1.2) = 0.`,
    2: `784 × 128 + 128 = 100,480; 128 × 64 + 64 = 8,256; 64 × 10 + 10 = 650. Total 109,386 parameters.`,
    3: `Softmax of [1, 2, 3] is [0.090, 0.245, 0.665]. If the true class is the last one, the loss is −ln(0.665) = 0.408.`,
    4: `Yes: the final loss is 0.0006 and the predictions are [0, 1, 1, 0], which is XOR.`,
    5: `It stops at epoch 42; the best epoch was 22 with validation loss 0.218, and those weights are restored.`,
    say: `After a while the network stops learning the general pattern and starts memorising details of the training examples, including their noise. That keeps lowering the training loss, but those memorised details don’t hold for new data, so the validation loss starts to rise.`,
  },
  '06-cnns': {
    say: `A dense network connects every pixel to every neuron, so a photo needs millions of weights, and it has to learn “edge” separately for every spot in the picture. A CNN slides one small filter over the whole image, reusing the same few weights everywhere, so an edge or an eye is found wherever it is.`,
  },
  '06-rnns-lstms': {
    say: `A plain RNN squeezes everything into one memory that is rewritten at every word, and the learning signal from early words shrinks a little at each step, so after many words the start has almost faded. An LSTM has a separate memory line with gates that decide what to keep, add and forget, so it can carry important information from the start for a long way.`,
  },
  '06-transformers': {
    say: `The chatbot reads your question, and for every word it looks back at all the other words to see which ones matter most here; that is attention. From that it scores every word it knows by how likely it is to come next, picks one, adds it to the text, and repeats, one word at a time. It usually doesn’t always pick the top word: it samples among the likely ones, controlled by a temperature setting, so the same question can give different answers.`,
  },
  '06-pytorch': {
    say: `optimizer.zero_grad() clears the gradients from the last batch. pred = model(x) makes the predictions. loss = loss_fn(pred, y) measures how wrong they are. loss.backward() works out each weight’s gradient. optimizer.step() moves every weight a little to reduce the loss. PyTorch adds new gradients to old ones, so without zero_grad each step uses the sum of all past gradients: the steps get bigger and wrong and training goes off course.`,
  },
  '06-tensorflow': {
    say: `In one epoch, model.fit goes through the whole training set in batches; for each batch it predicts, computes the loss, gets the gradients and updates the weights, and at the end it scores the validation data and runs callbacks like early stopping. I would write the loop myself with GradientTape when I need something fit doesn’t do: a custom loss that needs two models (as in a GAN), unusual update rules, or step-by-step control and debugging.`,
  },
  '06-gpu-computing': {
    say: `To write each word, the GPU has to read the model’s whole set of weights from memory, and that reading, not the maths, is the slow part. If 32 users are batched together, one read of the weights produces a word for all 32, so the cost is shared. Serving many users at once is almost as fast as serving one, which makes each word much cheaper.`,
  },
  // ------------------------------------------------------------ 08 LLMs
  '08-alignment': {
    say: `RLHF starts from an SFT model. People compare pairs of its answers, a reward model learns to predict their choice, and reinforcement learning (PPO, or GRPO) pushes the model toward high-reward answers, with a KL penalty so it doesn’t drift from the SFT model. DPO gets the same effect with one simple loss on the preference pairs: no reward model, no sampling, no RL loop, so it is cheaper and more stable. Reward hacking is when the model finds answers the reward model likes but people wouldn’t, like long, flattering or repeated answers; in my run the reward went up while accuracy fell to 1%. You catch it by checking real quality, not just the reward.`,
  },
  '08-small-models': {
    say: `First I would measure: a held-out set from real traffic, scored on the big model, plus its cost and latency. Then I would try the cheap wins: a small model that is good at the task, like a 1B to 4B model, quantized to 4-bit. If it falls short, I distill: the big model labels thousands of real prompts, and I fine-tune the small one on those answers, with logits too if I run the teacher myself. Pruning can shrink it further, followed by a short fine-tune to heal. I would ship only if it scores close enough to the big model on the same test set, is really faster on the target hardware, and passes the safety checks, and I would keep the big model as a fallback for hard requests.`,
  },
  '08-synthetic-data': {
    say: `I would start from real examples to learn what the task looks like, then generate many varied prompts with seeds and personas and have a strong model answer them. Every example goes through a filter: a check by code if the task allows, otherwise an LLM judge, plus spot checks by people. Then I deduplicate, remove anything close to the test set, and train on real plus synthetic, evaluating only on real held-out data. What can go wrong: the generator’s mistakes and biases get copied, the data is narrow and repetitive, training repeatedly on model output causes collapse, test questions leak in, personal data slips through, and some providers’ terms forbid training on their outputs.`,
  },
  // ------------------------------------------------------------ 09 generative AI
  '09-text-generation': {
    say: `I start from the task: for facts, code or JSON I use low temperature or greedy decoding, plus a max length and stop sequences; for creative text I use temperature around 0.7 to 1 with top-p sampling, and a repetition penalty if it loops. I fix a seed when I need repeatable tests. To evaluate, I build a test set of real prompts, check format automatically, use reference metrics where there is one right answer, an LLM judge with a clear rubric checked against human ratings, and an A/B test with real users at the end.`,
  },
  '09-image-generation': {
    say: `A VAE squeezes images into a small code and decodes them back: stable and fast, but blurry on its own. A GAN trains a generator against a discriminator: sharp and fast at sampling, but unstable and less diverse. Autoregressive models write the image as tokens one by one: strong but slow. Diffusion learns to remove noise step by step, usually in a VAE’s latent space: best quality and diversity, slower to sample. To evaluate text-to-image I would use FID for realism, CLIP score for matching the prompt, and human ratings on a fixed prompt set, plus safety checks.`,
  },
  '09-audio-generation': {
    say: `The text is cleaned up and turned into sounds (numbers and abbreviations spelled out, then phonemes). An acoustic model turns that into a mel spectrogram, a picture of sound over time, or newer models predict audio-codec tokens like a language model does. A vocoder or codec decoder turns that into the waveform. For voice cloning, a short sample is turned into a speaker embedding that conditions the model. I’d evaluate with listener scores (MOS), word error rate by running speech recognition on the output, speaker similarity for clones, speed, and consent and watermark checks.`,
  },
  '09-video-generation': {
    say: `The video is compressed by an encoder into a small latent space, then cut into space-time patches, small cubes covering a few frames. A diffusion transformer learns to remove noise from those patches, guided by the text prompt; at generation it starts from pure noise, denoises step by step, and a decoder turns the result back into frames. Video is harder because every frame must agree with the ones around it, so objects keep their shape and motion looks physical, and because the data is far bigger, so it costs much more memory and compute.`,
  },
  '09-diffusion-models': {
    say: `The prompt goes through a text encoder, CLIP, to become vectors. Generation starts from random noise in a small latent space, not pixels. A U-Net then predicts the noise in that latent and removes some of it, over 20 to 50 steps, looking at the prompt through cross-attention at each step. Classifier-free guidance pushes the result further toward the prompt. Finally the VAE decoder turns the clean latent into a full-size image.`,
  },
  '09-multimodal-ai': {
    say: `CLIP has an image encoder and a text encoder trained together on hundreds of millions of image and caption pairs, so that a picture and its caption end up as nearby vectors (contrastive learning). For shop search, I would embed every product photo once and store the vectors in a vector database. When a customer types “red running shoes”, I embed the text and return the nearest images by cosine similarity. It also works with a photo as the query, and I’d mix in filters like price and stock.`,
  },
  '09-vision-language-models': {
    say: `A vision encoder, often a CLIP-style ViT, turns the photo into patch vectors; a small projector maps them into the language model’s token space, and the LLM reads them like extra words next to the question and writes the answer. To test hallucination I would use a set of photos with known answers, including questions about things that aren’t in the image, POPE-style yes or no checks, counting and reading text, and measure how often it invents objects. I’d also ask it to point to the region it is using.`,
  },
  // ------------------------------------------------------------ 10 RAG
  '10-document-processing': {
    say: `I would use the right loader for each type: a PDF parser with layout and table extraction (and OCR for scans), an HTML cleaner that drops menus and footers, and spreadsheets turned into rows with their headers. Each piece gets metadata: source, page, title, date and who may see it. I remove duplicates, then chunk along headings. Before trusting answers, I spot-check extracted text against the originals, especially tables, check nothing is empty or garbled, and test retrieval on real questions with known answers.`,
  },
  '10-embeddings': {
    say: `I would shortlist a few models from a public leaderboard like MTEB that fit our languages, document length, cost and whether data may leave our servers. Then I would build a small test set from our own documents: 50 to 100 real questions, each with the chunk that answers it. I embed everything with each model and measure recall@k and MRR. I pick the best trade-off, and after launch I watch retrieval metrics and user feedback, and rerun the test set whenever the model or data changes.`,
  },
  '10-vector-databases': {
    say: `For speed I would check the index: use an approximate index like HNSW, tune its search parameter (ef) for the latency and recall we need, and make sure vectors are normalised and the hardware has enough memory. Small customers are missed because the filter is applied after the approximate search: the top results are all from big customers and get filtered away. I would filter during the search, store a tenant id and use the database’s pre-filtering or a separate index per tenant, then measure recall per tenant.`,
  },
  '10-chunking-strategies': {
    say: `Incomplete answers usually mean the chunks cut steps or tables in half, or are too small to hold the full answer. I would chunk along the manual’s structure, headings and sections, keep tables and numbered steps whole, add a small overlap, and put the section title into each chunk. Then I’d compare a few sizes on a test set of real questions, measuring whether the needed text is retrieved. Parent-child retrieval also helps: search small chunks, but give the model the whole section.`,
  },
  '10-retrieval-strategies': {
    say: `Follow-ups like “and the price?” fail because the question alone doesn’t say what “it” is, so I would rewrite each question into a standalone one using the chat history before searching. Comparisons need facts from two products, so I would split the question into sub-queries, one per product, and merge the results. I’d also try multi-query or HyDE for vague questions, and measure recall on a test set of follow-up and comparison questions before and after.`,
  },
  '10-reranking': {
    say: `I would add a reranker: a cross-encoder that reads the question together with each of the top 20 chunks and scores how well it answers, then keeps the best 3 or 5 for the model. It is much more accurate than embedding similarity because it looks at both texts together. The cost is extra latency, roughly tens to a few hundred milliseconds for 20 chunks, plus GPU or API cost per query, so I’d measure the gain in top-3 hits against that delay.`,
  },
  '10-hybrid-search': {
    say: `Embeddings are good with meaning but bad with exact strings like error codes and order numbers, which look like noise to them. I would add keyword search, BM25, alongside the vector search and merge both lists with reciprocal rank fusion, so an exact code match rises to the top. I might also detect codes and order numbers with a pattern and look them up directly. Then I’d check on a test set with both normal questions and pasted codes.`,
  },
  '10-rag-evaluation': {
    say: `I would collect the failing conversations and build a test set from them plus normal questions, each with the right source. Then I measure each stage separately: did retrieval find the right chunk (recall@k), was the answer faithful to the chunks, and did it actually answer the question, using an LLM judge checked against some human labels. That shows whether the problem is retrieval or generation. I fix that stage, rerun the same test set to show the scores went up, and keep it as a regression test.`,
  },
  // ------------------------------------------------------------ 11 agents
  '11-agent-architecture': {
    say: `I would give the model a few narrow tools: look up an order, check the refund policy, and issue a refund, with the amount checked in code against the order. The agent loops: read the request, call tools, decide. Refunds over a limit, or anything unclear, go to a human for approval. Every step is logged. I would limit the steps per request, never let the customer’s text change the rules, and measure correct-decision rate on a test set, the share sent to humans, wrong refunds, cost and time.`,
  },
  '11-tool-calling': {
    say: `Sixty tools is too many choices at once. I would look at the traces where it picked wrong, then rewrite tool names and descriptions so each says clearly when to use it and when not to, and merge or remove tools that overlap. I would show only the tools relevant to the current request, by routing or retrieving tools first, or split into a few specialised agents. Then I’d measure tool-choice accuracy on a test set before and after.`,
  },
  '11-function-calling': {
    say: `I would use the provider’s structured output or strict JSON schema mode so the arguments always parse, and validate them in code with a schema like Pydantic, sending errors back so the model can retry. The refund amount is never trusted from the model: my code checks it against the order and the policy limit, and large amounts need a human. I’d make the refund call idempotent so a retry can’t pay twice, and log every call.`,
  },
  '11-agent-memory': {
    say: `I would keep two kinds of memory: the conversation itself, trimmed or summarised so it fits, and long-term facts about the user stored in a database keyed by user id. Facts like an address are saved as structured fields with a date, and a new address replaces the old one instead of being added next to it. At the start of each session I load the relevant facts, and I let the user see and delete what is stored.`,
  },
  '11-planning-reasoning': {
    say: `I would have it write a short plan first, then carry out each step with tools and check the result before moving on, like ReAct with a plan. For harder tasks it can re-plan when a step fails, and code or a validator checks key results instead of trusting the model. I would give it examples of good plans and break very long tasks into smaller ones. To know it worked, I measure task success on a fixed set of multi-step tasks, plus steps taken and cost, before and after.`,
  },
  '11-multi-agent-systems': {
    say: `Only if one agent is clearly failing because the job is too broad: too many tools, or very different skills mixed together. If so, I’d start with a simple router that sends each request to one specialist agent, like billing or shipping, each with its own tools, rather than agents chatting freely. Each extra agent adds cost, latency and new ways to fail. I would compare it with the single agent on the same test set for success rate, cost and time, and keep it only if it wins.`,
  },
  '11-mcp': {
    say: `I would build an MCP server that exposes our data as resources, for reading, and a few clear tools, for actions, with good descriptions and input schemas. Any MCP-compatible assistant can then connect to it. For security I would use OAuth so each user only reaches their own data, give tools the least access they need, validate every input, require confirmation for actions that change things, rate-limit, log every call, and treat what the tools return as data, never as instructions.`,
  },
  '11-agent-orchestration': {
    say: `I would run the agent as a durable workflow that saves its state after each step (checkpoints), so after a crash it resumes from the last step instead of starting over. Every action with side effects, like a refund, gets an idempotency key so a retry can’t pay twice. I’d set a maximum number of steps and a time and cost budget to stop loops, add retries with backoff for tool errors, a human approval step for risky actions, and tracing so I can see what happened.`,
  },
  '11-agent-harness': {
    say: `The harness is everything around the model: the loop that sends the conversation and tool definitions, runs the tools the model asks for and feeds the results back, plus stop conditions, budgets, permissions and hooks. The same model can be a much better agent in a better harness. Good context engineering means the window holds only what this turn needs: a short, stable prefix of system prompt, tools and notes that never changes so caching works; files loaded just in time with search and read tools instead of pasting the repository; big tool outputs cut down; and for long tasks, compaction plus a notes file so key findings survive.`,
  },
  '11-agent-safety-evals': {
    say: `For safety I layer it. Permission rules decide allow, ask or deny for every tool call: reads and tests allowed, edits in the project allowed or asked, installs and pushes asked, secrets and destructive commands denied. Commands run in a sandbox: a container with its own folder, no secrets in the environment, time and memory limits and no network except an allowlist. Anything from outside, web pages or issues, is treated as data, and after the agent reads it, any risky action needs a person. Hooks log every call. To know a new version is better, I run a fixed task set with automatic checkers several times on old and new, compare pass rate, pass^k, cost and steps on the same tasks, check the traces for forbidden actions, and only ship if it is clearly not worse.`,
  },
  // ------------------------------------------------------------ 12 frameworks
  '12-langchain': {
    say: `Not automatically. LangChain gives one interface across model providers, ready-made pieces for prompts, output parsing, retrieval and tool calling, streaming, and tracing through LangSmith, which saves time if we plan to add RAG or agents or switch providers. The cost is another dependency, more layers to debug, and an API that changes often. If our calls are simple, I’d keep the direct SDK; if we’re building RAG or agents, I’d adopt it for those parts.`,
  },
  '12-langgraph': {
    say: `I would model the chatbot as a graph: nodes for the model, the tools, and a refund-approval step, with edges deciding where to go next. A checkpointer saves the state after every step to a database, keyed by a thread id per customer, so it remembers the conversation and can resume an order after a crash. For refunds, an interrupt pauses the graph before the refund tool until a manager approves, then it carries on from that exact point.`,
  },
  '12-llamaindex': {
    say: `I would load the PDFs with a PDF reader (with a parser that keeps tables), split them into chunks with metadata like policy name and date, embed them and store them in a vector store, not in memory. A query engine retrieves the best chunks, reranks them and answers with sources. For WhatsApp I would use a chat engine with memory per phone number, behind a webhook. I would test it on real policy questions with known answers and say “I don’t know” when nothing relevant is found.`,
  },
  '12-hugging-face': {
    say: `I would read the model card: what it was trained on, what it is for and its known limits. Then the licence, whether commercial use is allowed, and who publishes it. I check the files are safetensors, not pickle files that can run code, and pin an exact commit. Then I test it myself on our own data for accuracy, speed, memory and bias, because leaderboard scores rarely match our task.`,
  },
  '12-transformers': {
    say: `I would load a pretrained model like a small BERT with AutoTokenizer and AutoModelForSequenceClassification, with our labels. I tokenize the labelled reviews, split them into train, validation and test, and train with the Trainer for a few epochs at a small learning rate, picking the best checkpoint by validation F1. Then I check it on the test set, save the model and tokenizer, and serve it behind an API (a pipeline inside FastAPI, for example) that our app calls.`,
  },
  '12-vllm': {
    say: `I would run vLLM’s OpenAI-compatible server on a GPU with enough memory for the weights plus the KV cache, for an 8B model in 16-bit a 24 to 48 GB card, or a quantized model on a smaller one. vLLM’s continuous batching and PagedAttention let it serve many users at once. To know it can take the traffic, I load-test with our real prompt and answer lengths at rising numbers of users and watch time to first token, tokens per second and errors, then add replicas as needed.`,
  },
  '12-ollama': {
    say: `I would run Ollama on a machine in the office, with an open model sized for its GPU or RAM, quantized if needed. The app talks to Ollama’s local API, and for answers from their documents I would add RAG with a local embedding model and a local vector store, so nothing leaves the building. I would block outbound internet from that machine, put the API behind authentication on the office network, and test that quality and speed are good enough for their staff.`,
  },
  // ------------------------------------------------------------ 13 vector databases
  '13-pinecone': {
    say: `I would put all sellers in one index and give each seller its own namespace, so every search only looks inside that seller’s catalogue and data can’t mix. Each product is a vector of its title and description, with metadata like category, price and stock for filters. For search I embed the query and search the seller’s namespace with filters, maybe combined with keyword search for exact names. Serverless Pinecone keeps cost low for small sellers.`,
  },
  '13-weaviate': {
    say: `I would create one Product collection with multi-tenancy turned on and one tenant per seller, so each seller’s data is stored and searched separately and idle tenants can be put to sleep. Each product gets a vector from a configured embedding model and properties like price and category for filters. For search I use Weaviate’s hybrid search, which mixes vector and keyword scores, always scoped to the seller’s tenant.`,
  },
  '13-milvus': {
    say: `I would embed each image with a vision model like CLIP and store the vectors in a distributed Milvus cluster, with a shop id field and partition key so search can be limited to one shop. At 50 million vectors I would use an index like IVF_PQ or DiskANN to cut memory, or HNSW if we can afford the RAM, and tune it for our recall and latency targets. Inserts go through in batches, and I load-test search with real queries before launch.`,
  },
  '13-chroma': {
    say: `Yes, Chroma is a good fit for 3,000 articles: it is simple, runs embedded in our app or as a small server, and stores the vectors with metadata. I would chunk each article, embed and add it with metadata like product and URL, retrieve the top chunks for each question and have the model answer with links. I would move off it when we need many tenants, millions of vectors, high availability or heavy traffic, to a managed or distributed database.`,
  },
  '13-qdrant': {
    say: `I would use one collection for all shops with a shop_id payload field, indexed and marked as the tenant key, so searches filter by shop efficiently. The 3 very large shops get their own shards, so they don’t slow down the others. Each point has a dense vector for meaning and a sparse vector (like BM25) for keywords, and I search both and merge them with Qdrant’s hybrid query, always filtered by shop.`,
  },
  '13-postgresql-pgvector': {
    say: `Since the app is already on Postgres, I would start with pgvector: products and their embeddings live in the same table, so filters by seller, price and stock are normal SQL in the same query, there are no sync problems, and backups and permissions already exist. An HNSW index is fast enough at this size. I would move to a separate vector database only if we reach many millions of vectors, need much higher query traffic, or search starts slowing down the main database.`,
  },
  // ------------------------------------------------------------ 14 backend
  '14-fastapi': {
    say: `One POST endpoint takes the question and product id, validated with a Pydantic model. The handler is async: it loads the product details, calls the LLM with an async client and a timeout, and streams the answer back with server-sent events so the React app shows it word by word. I add CORS for the shop’s domain, authentication and rate limits, retries and a fallback when the model fails, caching for repeated questions, logging, and a health check, and I run it with several Uvicorn workers.`,
  },
  '14-flask': {
    say: `The new parts are an endpoint that calls the LLM with a timeout and error handling, streaming the reply with a generator so users see it as it comes, keeping the API key in config, and rate limiting. Flask is synchronous, so each slow LLM call holds a worker, which limits how many chats run at once. I would move to FastAPI when there are many users at once or lots of streaming, because async handles many waiting calls cheaply.`,
  },
  '14-rest-apis': {
    say: `Resources are products and descriptions: POST /v1/products/{id}/descriptions starts a job, and the job is a resource too. Because writing can take a while, it returns 202 with a job URL to poll, or a webhook when done. Errors use clear status codes, 400, 401, 404, 409, 429, with a JSON body. POST requests accept an Idempotency-Key so retries are safe. Lists use cursor paging. Limits are per API key with 429 and Retry-After, and the version is in the URL.`,
  },
  '14-websockets': {
    say: `I would use WebSockets with a small JSON message protocol: type, chat id, message id and text. The connection is authenticated with a short-lived token when it opens, and each user may only join their own chats. Pings every 20 to 30 seconds detect dead connections, and the client reconnects and fetches missed messages by id. I’d cap message size and rate. To scale over many servers, messages go through Redis pub/sub or a broker so any server can deliver to any connected user.`,
  },
  '14-authentication': {
    say: `Users sign in through an identity provider with OAuth and OIDC, with multi-factor for sellers. The dashboard uses a secure, HTTP-only session cookie; a separate API uses short-lived access tokens with refresh tokens. Sellers can create API keys for their own integrations; we store only a hash and allow scopes and revoking. Roles like owner and staff decide what each person can do. The AI assistant acts with the user’s permissions, so its tools can only reach that seller’s data, and risky actions need confirmation.`,
  },
  '14-background-jobs': {
    say: `The upload endpoint saves the products and puts one job per product on a queue, like Celery or a similar worker queue with Redis, then returns at once with a batch id. Workers call the LLM for the description and the embedding model, with retries and backoff for rate limits and failures, and failed jobs go to a dead-letter queue. Each job is idempotent, keyed by product id and version, so a retry doesn’t create duplicates. Progress is saved per batch for the seller to see, and I monitor queue length, failures and processing time.`,
  },
  '14-streaming-responses': {
    say: `I would use server-sent events: the endpoint calls the model with streaming on and forwards each chunk as an event, ending with a done event. While streaming I collect the full text and save it when it finishes, or mark it partial if it stops. The stop button closes the connection, and the server notices and cancels the model call so we stop paying. I send pings to keep proxies from closing idle connections, turn off proxy buffering, support reconnecting with the last event id, send errors as an event, and load-test with many streams at once.`,
  },
  // ------------------------------------------------------------ 15 MLOps
  '15-experiment-tracking': {
    say: `I would use one tracking server, like MLflow, that everyone logs to. Every run records the git commit, the data version, all parameters or the prompt template, the metrics, and the outputs like the model file or sample answers, tagged by project. Prompts are tested on the same fixed evaluation set so results are comparable. With the commit, data version and settings saved, anyone can rerun a result, and the UI lets the team compare runs side by side.`,
  },
  '15-model-versioning': {
    say: `Every trained model goes into a registry with a version number, linked to the code, data and metrics that produced it. Promotion goes through stages: it must pass evaluation, then shadow or canary traffic, before an alias like “production” is moved to it. The serving system loads whatever the alias points to, so rolling back means moving the alias back to the previous version. For LLM features I version the prompt, the model name and its settings together as one unit, and treat them the same way.`,
  },
  '15-mlflow': {
    say: `Everyone logs experiments to a shared MLflow tracking server: parameters, metrics, the commit and the model, with autolog for common libraries. The best run’s model is registered in the Model Registry, and an alias like “champion” marks the one in production after review. It is served with mlflow models serve or loaded by our API. For an LLM feature I log prompts as artifacts or in the prompt registry, trace calls, and use mlflow.evaluate with LLM judges to compare prompt versions.`,
  },
  '15-dvc': {
    say: `Git keeps the code and small .dvc files that point at each data version, and the real data lives in remote storage like S3, so checking out a commit gives the exact data used. Pipelines are written as stages in dvc.yaml with their inputs and outputs, so dvc repro only reruns what changed. Each experiment run logs the data version with its metrics in the tracker. In CI, a pull request runs dvc pull and dvc repro and reports the metric changes against main.`,
  },
  '15-model-monitoring': {
    say: `Green dashboards usually watch the system, uptime and latency, not whether predictions are right. I would compare recent input data with the training data for drift, check the score distribution, and, once outcomes arrive, compare actual defaults with predicted ones by segment to find where it broke, such as a new customer group. Then I’d add monitoring of data drift, prediction drift and real performance with alerts, retrain on recent data, and set a regular review.`,
  },
  '15-ci-cd-pipelines': {
    say: `Opening the pull request triggers CI: linting, unit tests, data checks and a small training run. Then the model is trained on the full data and evaluated against the current production model on a fixed test set; it must beat it and pass fairness and speed checks. After review and merge, the model is registered and packaged into a container. It goes to staging, then shadow or canary traffic in production while metrics are watched, and only then to all traffic, with automatic rollback if they get worse.`,
  },
  '15-model-evaluation': {
    say: `Before shipping I would check that the test data matches real production data and has no leakage, that the gain is bigger than random noise (confidence intervals), and how it does per segment, not just on average. I’d check calibration, speed and cost too. After shipping, I run it in shadow mode, then an A/B test on the business metric, and watch it per segment with a quick way to roll back.`,
  },
  '15-observability': {
    say: `I would start with the dashboards for latency, comparing this afternoon with normal, and check what changed at that time: a deploy, a config change, traffic. Then I’d open traces of slow requests to see which span grew: retrieval, the LLM call, a tool or the database. If it is the model call, I check time to first token, output length, rate-limit retries and the provider’s status. Logs with request ids give the details. Once found, I fix it and add an alert on that metric.`,
  },
  // ------------------------------------------------------------ 16 infrastructure
  '16-docker': {
    say: `I start from a slim Python base image pinned to a version. I copy requirements.txt and run pip install before copying the app code, so code changes don’t reinstall packages. A multi-stage build installs anything that needs compilers in a builder stage and copies only the result into the final image. I add a .dockerignore, run as a non-root user, don’t bake secrets or big model weights into the image, add a health check, and start Uvicorn with an exec-form CMD so it gets stop signals.`,
  },
  '16-kubernetes': {
    say: `I would run kubectl describe pod and look at the events and the last state: exit code 137 means it was killed, usually for memory (OOMKilled), and failed probes show there too. Then kubectl logs --previous for the crashed container. A common cause after a deploy is that loading the model takes longer than the liveness probe allows, so Kubernetes kills it; the fix is a startup probe or longer delays. Otherwise I fix the memory limits or the bad config, or roll back with kubectl rollout undo.`,
  },
  '16-cloud-computing': {
    say: `The web app and API run as containers on a managed service that scales, like Cloud Run, App Runner or a small Kubernetes cluster. Documents live in object storage, embeddings in a managed vector database or Postgres with pgvector, and the LLM is a provider API, unless the data rules require self-hosting. Everything sits in a private network, secrets in a secrets manager, access with least-privilege roles. To keep it affordable I scale to zero when idle, cache answers, pick smaller models where they’re good enough, and set budget alerts.`,
  },
  '16-gpu-infrastructure': {
    say: `First the memory: an 8B model in 16-bit needs about 16 GB for the weights, plus room for the KV cache that grows with users and context, so a 24 to 80 GB GPU, or a smaller one with a quantized model. Then I load-test with vLLM at our real traffic and prompt lengths to see how many users one GPU handles while staying within our latency target, and divide peak traffic by that for the count, plus spare. It is worth it if the cost per million tokens beats the API price at our volume, counting staff time.`,
  },
  '16-model-serving': {
    say: `On the model side: export to an optimised format like ONNX or TensorRT, quantize, and warm it up at start. On the server: batch requests together, run several workers or replicas, cache repeated requests, and make I/O async. Under peak traffic I would autoscale on queue length or GPU use, add a queue with timeouts, and shed load with 429s instead of crashing. Then I load-test to confirm the p95 latency and the throughput.`,
  },
  '16-distributed-training': {
    say: `If it is too slow but fits, I use data parallelism (DDP): each GPU gets a copy of the model and part of each batch, and gradients are averaged. Because it barely fits, I would use FSDP or ZeRO to split the weights, gradients and optimizer state across GPUs, with mixed precision and gradient checkpointing for memory. At 32 GPUs I scale the batch size and learning rate with warmup. I check that the loss curve matches a smaller run, the scaling efficiency, that the network between machines is fast, and that checkpoints save and restore.`,
  },
  '16-ray': {
    say: `I would use Ray Data: read the documents from storage in parallel, split them into batches, and map_batches with a class that loads the embedding model once per GPU actor and embeds batch after batch. Ray spreads the actors over all GPU machines and streams data through, so CPUs do reading and tokenizing while GPUs embed. The results are written back to storage or the vector database in batches. Ray handles failed tasks by retrying them, and I would tune batch size and the number of actors per GPU.`,
  },
  '16-aws-azure-gcp': {
    say: `I would use the model through the cloud’s own service in an EU region, Bedrock on AWS, Azure OpenAI or Vertex AI, with data residency kept in the EU. The bot runs in a private network and calls the model through a private endpoint, with an IAM role or managed identity instead of API keys, and secrets in the secrets manager. I would request enough quota (tokens per minute) ahead of launch, add retries with backoff for 429s, maybe a second region as fallback, and set budget alerts and logging.`,
  },
  // ------------------------------------------------------------ 17 security
  '17-prompt-injection-defense': {
    say: `I treat every email as untrusted data: it is clearly marked as content, never as instructions, and the agent that reads emails can’t issue refunds by itself. The refund tool checks everything in code: the order exists, belongs to this customer, the amount fits the policy limit, and large refunds need a human. I would add an injection classifier on input, give tools the least power needed, check outputs, log everything, and red-team it with injected emails before launch.`,
  },
  '17-data-privacy': {
    say: `I would collect only what the bot needs and find and mask personal data like emails, card and phone numbers before chats go to the LLM or into the RAG store. I’d use an API provider with a data agreement, no training on our data and an EU region if needed. Chats are stored encrypted, with access control and a retention period after which they are deleted. Users are told in the privacy notice, and we support requests to see or delete their data.`,
  },
  '17-model-security': {
    say: `Downloaded models can contain code: pickle files run code when loaded, so I only use safetensors from trusted publishers, pinned to a version and scanned. Models can also have hidden backdoors, so I test them. Fine-tuning on customer data risks the model memorising and repeating it, so I remove personal data first and test for leaks. I’d also protect the model files and the API from theft, with access control and rate limits, and keep track of where every model came from.`,
  },
  '17-ai-red-teaming': {
    say: `I would list what could go wrong: refunds that shouldn’t happen, leaking other customers’ data, harmful or off-brand replies, and prompt injection through messages. Then I’d build attack test sets for each, by hand and automatically with tools that generate jailbreak and injection variants, and run them against the real bot with its tools in a test environment. Every failure is fixed with a guardrail or tool limit and added to a regression suite that runs before each release, and testing continues after launch.`,
  },
  '17-guardrails': {
    say: `On input: block abuse, detect prompt injection and mask personal data. On tools: the refund tool checks in code that the order belongs to the customer and the amount is within policy, larger refunds need a human, and there are limits per customer per day. On output: check the reply for leaked data, off-topic or harmful content, and that any promised refund matches what the tool really did. Everything is logged, and blocked cases get a polite handoff to a human.`,
  },
  '17-responsible-ai': {
    say: `I would compare outcomes across groups, gender, age, ethnicity where we may legally measure it, using selection rates and the four-fifths rule, and test with paired CVs that differ only in a name or a gap year. I’d remove features that stand in for protected traits. For accountability, a human makes the final decision, the screener gives reasons that can be checked, candidates are told AI is used and can ask for review, and every decision is logged and audited regularly.`,
  },
  '17-ai-governance': {
    say: `I would start with an inventory: list the five tools, what each is used for, what data it touches and who owns it. Then I would classify each by the EU AI Act’s risk levels, since uses like hiring or credit are high-risk and bring the most duties. Next I’d write a short AI policy, name owners, and for the riskier ones add documentation, human oversight, testing and monitoring, check vendor contracts and data protection, and train staff.`,
  },
  // ------------------------------------------------------------ 18 projects
  '18-ai-chatbot': {
    say: `I built a support chatbot: a React chat window, a FastAPI backend that streams replies, an LLM with a system prompt, RAG over the help articles, and tools for order lookups. The hardest problem was wrong answers when the documents didn’t cover the question; I fixed it with better retrieval, a rule to say “I don’t know” and hand off to a human. I knew it worked from a test set of real questions scored before every release, and from live metrics: resolution rate, handoffs and thumbs up.`,
  },
  '18-rag-knowledge-assistant': {
    say: `I would sync pages from Confluence and the HR system on a schedule, chunk them by heading, and store each chunk with its source and its access list: the groups that may read the original page. When a user asks, I get their groups from the company login and filter the search to chunks they may see, inside the vector search, before the model sees anything. Answers cite their sources, and permission changes are synced quickly. I would test that restricted content never appears for the wrong users.`,
  },
  '18-ai-coding-assistant': {
    say: `The assistant reads the failing test and the code around it, proposes a change, and runs the tests in a sandbox container with no secrets and limited network. It loops until the tests pass or it hits a step limit. It never pushes to main: it opens a pull request with an explanation, and a human reviews and merges. To know it works, I measure on a set of real past bugs with tests: share fixed, share of PRs merged without changes, and whether it broke other tests.`,
  },
  '18-recommendation-engine': {
    say: `For known users I would combine collaborative filtering, people who bought this also bought, with content similarity from product embeddings: generate candidates, then rank them with a model on clicks and purchases. New users get popular and trending items, then quickly personalised from their first clicks. New products get shown through content similarity and a little exploration. I’d check offline with recall@k and NDCG on held-out history, then an A/B test on click-through, conversion and revenue.`,
  },
  '18-ai-research-agent': {
    say: `The agent plans the questions to answer, searches trusted sources, reads the actual pages, and saves each fact with its source link and the exact sentence it came from. The brief may only state facts that have a saved source, with citations, and a checking step makes sure every claim is supported by its quote, removing or flagging what isn’t. Gaps are stated as “not found” instead of guessed. A human reviews the brief before anyone acts on it.`,
  },
};
