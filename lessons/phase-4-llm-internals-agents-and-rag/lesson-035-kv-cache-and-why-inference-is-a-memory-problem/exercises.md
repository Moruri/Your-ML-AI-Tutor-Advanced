# Lesson 035 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_035
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-035-kv-cache-and-why-inference-is-a-memory-problem/lesson.py my_work_035/
cd my_work_035
python lesson.py
```

A full run takes a few seconds. The useful pieces: `forward(ids, start,
cache)` runs tokens through the model (with or without a cache),
`new_cache()` makes an empty one, `generate_with(prompt, n, store)` does
cached greedy decoding where `store(K, V)` decides what the cache keeps,
`exact_ids` holds the exact answer to compare against, `kv_bytes(...)`
is the size formula, and `FLOPS[0]` counts multiply-adds.

---

## 1. Size a cache by hand

A 13B-class model has 40 layers and 40 heads of 128 dimensions, and you
serve it in fp16.

a) How many bytes of cache per token?
b) How much for one 4,096-token conversation?
c) A newer version of the model uses grouped-query attention with 8 KV
   heads. Same conversation?

<details>
<summary>Check yourself</summary>

a) 2 x 40 x 40 x 128 x 2 = **819,200 bytes**, about 0.78 MiB.

b) x 4,096 = 3,355,443,200 bytes, **3.125 GiB** for one conversation.

c) KV heads go from 40 to 8, so a fifth: **0.625 GiB**. The query heads
are unchanged (still 40, in five groups of eight sharing each K and V),
so the formula only sees the KV heads.

</details>

---

## 2. How much was wasted?

Ignore attention scores and count only the per-position work (the Q, K,
V and output projections and the MLP): call it one unit per position
per step.

a) Without a cache, how many units does generating *n* tokens from a
   1-token prompt cost? With a cache?
b) What's the ratio for n = 240? For n = 2,000?
c) Section 1 measured 138x for 240 tokens. Why is that bigger than your
   answer to (b)?

<details>
<summary>Check yourself</summary>

a) Without a cache, step *t* processes *t* positions: 1 + 2 + ... + n =
**n(n+1)/2**. With a cache, one per step: **n**.

b) The ratio is (n+1)/2: **about 120x** for 240 tokens and **about
1,000x** for 2,000. The waste grows with the length of the answer.

c) Two reasons. Attention scores are worse than linear without a cache
(each step compares every pair, so the total grows like n cubed), and
our prompt was 16 tokens, which the no-cache loop re-reads at every
step too. The per-position part alone is close to your estimate.

</details>

---

## 3. Diagnose the deployment

Say what's going on in each, using today's ideas.

a) A team quantises their model from fp16 to 4-bit. Answers now come
   out about three times faster, but the delay before the *first*
   word of a long-prompt answer barely changes.
b) A chat service runs fine all morning, then starts failing with
   out-of-memory errors after lunch, although the number of users
   hasn't grown. Conversations have been getting longer.
c) "Our GPU shows 15% utilisation while generating. We should buy a
   faster GPU."
d) To save memory, a team keeps only the last 1,000 tokens of the
   cache. The bot now ignores rules that were in the system prompt at
   the start of long chats.

<details>
<summary>Check yourself</summary>

a) **Decode is memory-bound, prefill isn't.** Generating each word
streams every weight, so 4x fewer bytes is nearly 4x faster. The first
word waits for prefill, which processes the whole prompt at once and
is closer to compute-bound, so smaller weights help it much less.

b) **The cache grows with every token.** Each conversation's cache is
(tokens x 0.5 MiB or so), so longer chats mean more memory for the
same number of users. Cap the context, quantise the cache, or admit
fewer simultaneous long conversations.

c) **Low utilisation at batch 1 is the memory wall**, not a slow chip.
The arithmetic units are waiting for weights. Batch more requests
together first (section 2: 64x the work for about 7x the time); a
faster chip with the same memory bandwidth won't help much.

d) **A window forgets the start**, and the start is where the system
prompt lives. Keep the system prompt's cache entries permanently and
window the rest (exercise 4 tests exactly this), or summarise old turns.

</details>

---

## 4. Hands-on: keep the first few tokens

A plain 32-token window matched the exact answer on 80 of 240 tokens.
Researchers found that models put a surprising amount of attention on
the very first tokens of a sequence, whatever they say, so throwing
those away hurts more than throwing away other old tokens. (The idea is
known as **attention sinks**.)

1. Write `sink_store(s, w)`: keep the cache's first `s` tokens and its
   last `w` tokens, and drop the middle. (Until the cache is longer
   than `s + w`, keep everything.)
2. Predict, then compare with `generate_with` and `exact_ids`: a plain
   window of 32, then `sink_store(1, 31)`, `sink_store(4, 28)` and
   `sink_store(16, 16)`. All four keep 32 tokens.
3. Which would you rather ship, and what would you check before
   trusting the result on a real model?

<details>
<summary>What you should see</summary>

The same memory gives quite different answers: about **80** matching
tokens for the plain window, **93** keeping 1 first token, **103**
keeping 4 and **100** keeping 16. Keeping a few of the first tokens
helps; keeping too many of them leaves too little recent context. Our
model is random, so the reason here is mostly that the first tokens
carry the prompt; in trained models the attention-sink effect adds to
that. Before shipping you'd measure on a real model with real long
conversations, and check the cases that matter (does it still obey the
system prompt?) rather than average agreement alone.

</details>

---

## 5. Hands-on: watch the memory wall

Section 2 argued that a matrix-vector product is limited by how many
bytes it reads. Test that directly.

1. Time `x @ M` for an 8192 x 8192 matrix `M` and a single row `x`,
   first in float64, then in float32 (use the median of ten runs).
   Predict the ratio first.
2. The float64 matrix does exactly the same number of multiply-adds.
   What does the ratio tell you?
3. Using your float32 time, estimate your machine's GB/s and the
   batch-1 decode ceiling for a 7B model in fp16 and in 4-bit.

<details>
<summary>What you should see</summary>

Float64 (512 MiB) takes **at least twice** as long as float32 (256 MiB);
on my machine it was 2.5 to 4 times. Same arithmetic, twice the bytes,
twice (or more) the time: the work is paying for memory traffic, not
multiplies. (Above 2x usually means float64 also gets less help from
the CPU's vector units and caches.) The ceiling is bytes / time, then
bandwidth / 14 GB and bandwidth / 3.5 GB; section 2's output did the
same sum. Expect run-to-run noise, especially on a busy machine, which
is why you take a median.

</details>

---

## 6. Optional puzzle: share the prompt, share the cache

A support service has a 2,000-token system prompt that's identical for
every user, followed by each user's own message.

a) Can the cache for those 2,000 tokens be computed once and reused for
   every request? Why does causal attention make this safe?
b) An engineer moves the current date and time to the *start* of the
   system prompt "so the model always knows it". What happens to the
   reuse, and where should the date go instead?
c) Why couldn't a bidirectional encoder (the BERT style, where
   every token sees every other) reuse a cache like this?

<details>
<summary>One answer</summary>

a) **Yes.** In causal attention a token's keys and values depend only
on the tokens *before* it, so the cache for an identical prefix is
identical, whatever follows. Engines call this **prefix caching**: it
skips most of the prefill and saves memory if requests share the
stored copy.

b) The date changes every request (or every minute), and every token
after it now has different keys and values, so **the whole shared
prefix is invalidated**. Put anything that changes **at the end** of
the system prompt, after the stable part.

c) In a bidirectional model, every token's representation depends on
the tokens *after* it too, so appending a user message changes the
keys and values of the earlier tokens. Nothing can be reused, which is
one reason generation uses causal decoders.

</details>
