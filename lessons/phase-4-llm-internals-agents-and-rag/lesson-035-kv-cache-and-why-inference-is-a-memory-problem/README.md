# Lesson 035 - KV cache and why inference is a memory problem

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 2 | Tuesday 2026-12-08

> **Goal:** Implement a tiny key-value cache and show why incremental
> decoding is faster than recomputing attention.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes about
five seconds on a laptop CPU.

---

Lesson 034's decoding loop was simple: ask the model for a distribution,
pick a token, append it, ask again. With the trigram model that was
cheap. With a Transformer, the obvious way to "ask again" is to feed the
whole sequence back in and run every layer over every position, even
though all but the last position gave exactly the same answers a moment
ago. Write 500 tokens that way and you've recomputed the start of the
prompt 500 times.

The fix is the **key-value (KV) cache**, and every serious inference
engine has one. It's a small idea with a large consequence: once you
stop wasting arithmetic, the bottleneck moves. Generating text stops
being a question of how fast your machine can multiply and becomes a
question of how fast it can **move bytes**, and how many bytes the
cache itself needs. That's why people talk about inference in GiB and
GB/s rather than FLOPs, and it explains a lot of design choices you'll
meet in real model cards.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-035-kv-cache-and-why-inference-is-a-memory-problem/lesson.py
```

It saves `output/kv_cache.png`: the work per generated token with and
without a cache, a batch-size timing that shows memory-bound behaviour,
and cache size against context length. The model and data are seeded,
so the counts and cache sizes will match these exactly. **Timings
won't**: they depend on your machine and what else it's doing. Read the
ratios, not the milliseconds.

## 1. The wasteful loop

The script builds the Transformer block from lesson 023 in numpy: two
layers, four heads of 16 dimensions, a 96-token vocabulary, random
weights. It's untrained, which is fine, because today is about
arithmetic, not prose. Every matrix multiply goes through a helper
`mm()` that counts multiply-adds, so we can measure work exactly rather
than guess it.

Here's the key observation. In causal attention, position *i* only
looks at positions up to *i*. So when you append token 17, the keys and
values for tokens 1 to 16 are **exactly what they were last step**. The
only new things are the new token's query, key and value. A KV cache
keeps every layer's keys and values from previous steps and, at each
step, runs just the new token through the network, appending its K and
V to the store.

Greedy decoding of 240 tokens after a 16-token prompt, both ways:

```
  same tokens?                                           -> True
  largest logit difference                               -> 3.1e-15
  multiply-adds: no cache / cache                        -> 4,819.6 M / 35.0 M (138x)
  wall time: no cache / cache                            -> 2.06 s / 0.05 s (42x)
  multiply-adds for step 1 / step 240, no cache          -> 1,737 k / 43,281 k
  multiply-adds for step 2 / step 240, cache             -> 109 k / 170 k
  what the cache holds now (layers, K/V, heads, tokens, hd) -> 2 x 2 x (4, 255, 16) = 65,280 numbers
```

The first two lines are the important ones: the cache is **not an
approximation**. Same tokens, logits equal to floating-point rounding
(3e-15). It's the same computation with the repeats taken out.

Then the arithmetic. Without a cache, step *t* processes all *t*
positions, and attention inside it compares every pair, so the step
cost climbs from 1.7 million multiply-adds to 43 million. Summed over
the whole answer that's roughly **cubic in the length for attention and
quadratic for everything else**. With the cache, each step processes
one position; only the attention scores (one query against *t* stored
keys) still grow with *t*, so the step cost creeps from 109 k to 170 k.
In total: 138 times less work, 42 times less wall time in my run. The
gap between those two numbers is a hint for section 2: the cached loop
does so little arithmetic per call that other costs start to dominate.

The price is the last line. To skip the recomputation you have to
**keep** something: two layers, keys and values, four heads, 255
tokens, 16 numbers each. Small here. Not small in a real model, as
section 3 will show.

## 2. Prefill versus decode

A chat request has two phases, and inference engines treat them
differently.

- **Prefill**: read the prompt. All prompt tokens are known up front,
  so they go through the network together in one pass, filling the
  cache. Each weight matrix multiplies a *matrix* of tokens.
- **Decode**: write the answer, one token per step, because each token
  depends on the one before. Each weight matrix multiplies a single
  *vector*.

Same tiny model, 256 tokens either way:

```
  256 tokens as one prefill pass                         -> 17.8 ms (70 us per token)
  256 tokens one at a time with the cache                -> 45.8 ms (179 us per token)
  same work, decode slower by                            -> 3x
```

Identical arithmetic, three times slower one token at a time. (In a toy
this size, Python's own overhead per call is part of it.) The deeper
reason shows up with a weight matrix big enough to look like a real
layer: 8192 x 8192 in float32, 256 MiB, too large to sit in the CPU's
caches. Multiply it by a batch of B vectors:

```
  an 8192 x 8192 float32 weight matrix (256 MiB), times a batch of B vectors:
    B = 1      2.07 ms in total    2.073 ms per vector
    B = 8      5.42 ms in total    0.678 ms per vector
    B = 64    15.00 ms in total    0.234 ms per vector
  B = 64 costs, compared with B = 1                      -> 7.2x the time for 64x the work
  this machine's weight-streaming rate (B = 1)           -> 129.5 GB/s
```

Sixty-four times the arithmetic for about seven times the time. With one
vector, the processor spends most of its time **waiting for the 256 MiB
of weights to arrive from memory**; each weight is fetched, used for a
single multiply-add, and thrown away. Give it 64 vectors and every
fetched weight does 64 multiply-adds, so the same memory traffic buys
far more work. That's what **memory-bound** means: the speed limit is
bytes per second, not multiplies per second.

Decoding is memory-bound because every generated token has to stream
**every weight in the model** through the processor once. So a rough
ceiling on decode speed at batch 1 is simply bandwidth divided by model
size. Using the rate measured above:

```
  ceiling for 7B parameters in fp16 (14 GB)              -> 9.2 tokens/s at batch 1
  ceiling for 7B parameters in 4-bit (3.5 GB)            -> 37.0 tokens/s at batch 1
```

Your numbers will differ, but the shape won't. This is why lesson 026's
quantisation matters so much more for inference than its effect on
FLOPs would suggest: **a 4-bit model is four times fewer bytes to
move**, so it decodes up to four times faster. And it's why servers
batch many users' requests together: at batch 1 the hardware is mostly
idle, waiting for weights; at batch 64 it shares each fetch among 64
people.

## 3. How big the cache gets

The cache stores, for every layer, every KV head, every token, a key
and a value of `head_dim` numbers:

```
cache bytes = 2 x layers x kv_heads x head_dim x tokens x batch x bytes_per_number
```

Plug in our toy and then a **7B-class shape**: 32 layers, 32 heads of
128 dimensions (a model width of 4096), stored in fp16.

```
  our tiny model, per token (float64)                    -> 2,048 bytes
  7B-class shape (32 layers, 32 heads x 128), fp16, per token -> 0.50 MiB
  7B-class shape, fp16 cache in GiB (the weights themselves are 13.0 GiB):
     context    batch 1    batch 8   batch 32
        2048        1.0        8.0       32.0
        8192        4.0       32.0      128.0
       32768       16.0      128.0      512.0
      131072       64.0      512.0     2048.0
  tokens in flight where the cache outweighs the model   -> 26,703 (e.g. batch 8 at 3,338)
```

Half a mebibyte **per token**. A single 2,048-token conversation needs
a gigabyte of cache. Eight users at 8,192 tokens need 32 GiB, more than
twice the model. A single 128 k-token document needs 64 GiB. Past about
27,000 tokens in flight (across all users), the cache is the biggest
thing in memory.

Now put sections 2 and 3 together. Batching helps throughput, but every
extra user brings their own cache, so **the batch size you can afford
is set by cache memory**. And every decode step has to read the whole
cache too, not just the weights, so long contexts slow decoding down
even when the weights are small. Inference is a memory problem twice
over: memory bandwidth limits speed, memory capacity limits how many
people and how many tokens you can serve.

## 4. Shrinking the cache

Three ideas you'll see in real model cards and serving engines, each
attacking a different factor in the formula.

**Fewer KV heads.** In **multi-query attention** (MQA) all query heads
share one key head and one value head; **grouped-query attention**
(GQA) is the middle ground, with groups of query heads sharing. Queries
keep their full variety; only the cache shrinks.

```
  multi-head (32 KV heads), 8192 tokens, batch 8         -> 32.0 GiB
  grouped-query (8 KV heads), 8192 tokens, batch 8       -> 8.0 GiB
  multi-query (1 KV head), 8192 tokens, batch 8          -> 1.0 GiB
```

The catch is that this is an architecture choice made **before
training**; you can't switch it on afterwards. Many recent open models
use GQA with 8 KV heads because it cuts the cache four times for a
small loss in quality.

**Fewer bytes per number, and fewer tokens.** These two you *can* apply
to an existing model, and the script checks each against the exact
cache from section 1:

```
  exact cache (check: matches section 1)                 -> True
    int8 cache             tokens matching exact 240/240   first difference at step none   largest logit error (first 20 steps) 0.007
    window of 128 tokens   tokens matching exact 190/240   first difference at step  130   largest logit error (first 20 steps) 0.000
    window of 32 tokens    tokens matching exact  80/240   first difference at step   22   largest logit error (first 20 steps) 0.319
    window of 8 tokens     tokens matching exact  27/240   first difference at step    3   largest logit error (first 20 steps) 3.649
```

An **int8 cache** (each key and value row stored as 8-bit integers with
one scale, lesson 026's trick) changes logits by at most 0.007 and
doesn't change a single generated token, at an eighth of our float64
size or half of fp16. Quantising the cache is cheap and usually safe;
it's checked, not assumed, here.

A **sliding window** keeps only the last *w* tokens. It's exact until
the sequence outgrows the window, and then the model is quietly reading
a different context from the one it was given. With a 128-token window
the first changed word arrives at step 130; with 32 tokens it's step
22, and only a third of the answer survives; with 8 tokens the output
is a different text almost immediately. Models *trained* with a sliding
window cope far better than ours, which never saw one, but the lesson
holds: **a window saves memory by forgetting**, and what it forgets is
the start of the conversation. Which, often, is where the instructions
were. That's tomorrow's lesson.

## What to remember

- A **KV cache** stores every layer's keys and values so each decode
  step runs only the new token. It's **exact**, not an approximation:
  same tokens, same logits.
- Without it, generation cost grows roughly with the cube of the length
  (attention) or the square (everything else). With it, each step is
  nearly constant work.
- **Prefill** handles the prompt in one matrix-shaped pass; **decode**
  handles one vector at a time and is **memory-bound**: every token
  streams every weight. Decode speed at batch 1 is roughly
  bandwidth / model bytes, which is why quantisation speeds it up.
- **Cache size = 2 x layers x kv_heads x head_dim x tokens x batch x
  bytes.** For a 7B-class shape in fp16 that's 0.5 MiB per token, and
  it overtakes the weights at a few tens of thousands of tokens.
- Shrink it with **GQA/MQA** (fewer KV heads, decided before training),
  **cache quantisation** (fewer bytes, usually safe), or a **window**
  (fewer tokens, which means forgetting).

## What to do now

1. Run `lesson.py` and look at `output/kv_cache.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 036, **Context, windows and long documents**. Today's
   window was a memory trick; tomorrow it's the main constraint: what
   to do when the document is longer than the model can see.
