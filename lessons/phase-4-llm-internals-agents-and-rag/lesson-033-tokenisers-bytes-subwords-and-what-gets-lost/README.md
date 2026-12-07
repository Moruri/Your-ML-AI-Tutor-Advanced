# Lesson 033 - Tokenisers: bytes, subwords and what gets lost

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 1 | Monday 2026-12-07

> **Goal:** Inspect a small BPE tokeniser and see how tokenisation
> changes what a model can notice.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes about
ten seconds on a laptop CPU.

---

Welcome to phase 4. In phase 3 you built attention, stacked it into a
block and trained a tiny language model. That model read characters,
which was honest but wasteful. Every model you'll fine-tune, prompt or
wrap in an agent this phase reads something else: **tokens**, integers
produced by a tokeniser that was trained before the model ever saw a
gradient, and then frozen.

That makes the tokeniser the one part of a language model nobody looks
at and everybody depends on. It decides how long your prompt is, and so
what it costs and how much fits in the window. It decides whether a word
is one familiar symbol or six strange ones. And it decides what the
model *can't* see: a model that gets `[·brakes]` as a single integer has
no direct view of the letters inside it.

Today we build a byte-pair encoding (BPE) tokeniser from scratch, the
same family GPT-2 and most models since use, train it on a small corpus
of help-desk messages, and then go looking for what it loses.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-033-tokenisers-bytes-subwords-and-what-gets-lost/lesson.py
```

It saves `output/tokenisers.png`: compression curves for three
languages, how long the learned tokens are, and how a letter-counting
model fares as tokens grow. Everything is seeded, so your numbers
should match these.

The corpus is embedded in the script: twenty hand-written messages to a
bike-share help desk in English and Swahili, plus 900 templated ones
("Bike 4127 at the museum station has a broken chain."). 120 lines are
held out. Real tokenisers learn from terabytes; ours learns from 47,000
characters. The ideas are the same, and you can watch every merge.

## 1. Text is bytes

Before any tokeniser, text has to become numbers, and the universal
answer is **UTF-8**: every character becomes one to four bytes.

```
  'bike': characters / bytes                           -> 4 / 4   62 69 6b 65
  'baiskeli': characters / bytes                       -> 8 / 8   62 61 69 73 6b 65 6c 69
  'café': characters / bytes                           -> 4 / 5   63 61 66 c3 a9
  'estación': characters / bytes                       -> 8 / 9   65 73 74 61 63 69 c3 b3 6e
  '🚲': characters / bytes                              -> 1 / 4   f0 9f 9a b2
  'Ñ': characters / bytes                              -> 1 / 2   c3 91
```

Plain English and Swahili letters are one byte each. An accented letter
is two, the bicycle emoji is four. So "how long is this text?" already
has two answers before we've done anything clever.

Bytes give us a vocabulary of exactly 256 symbols that can spell
**anything**: every language, every emoji, every typo. Nothing is ever
"unknown". The cost is length: a model reading raw bytes needs about
four or five steps for every English word, and attention's cost grows
with the square of the length (lesson 021). Tokenisers exist to make
the sequence shorter without giving up the guarantee.

## 2. Byte-pair encoding from scratch

The algorithm fits in a sentence: **start from bytes and keep merging
the most frequent adjacent pair into a new symbol.** In more detail:

1. **Pre-tokenise.** Split the text into words, each carrying its
   leading space: `"The bike at"` becomes `"The"`, `" bike"`, `" at"`.
   Merges never cross these boundaries. (We print the space as `·`.)
2. **Count pairs.** Over every word, weighted by how often the word
   appears, count adjacent pairs of symbols.
3. **Merge the winner.** The most common pair becomes token 256, then
   257, and so on. Rewrite every word with the new symbol and go back
   to step 2.

To **encode** new text you replay the merges in the order they were
learned. To **decode** you look each token's bytes up and join them.
That's the whole tokeniser: a list of merges and a table of bytes.
Four hundred merges on our corpus:

```
  merges learned / vocabulary size                     -> 400 / 656
  first 12 merges                                      -> [·t] [he] [ha] [·the] [li] [ke] [·c] [·b] [·s] [it] [·r] [is]
  six longest tokens                                   -> [·lililopinda] [·university] [·makumbusho] [·haifunguki] [·uliokatika] [·Tafadhali]
```

The first merges are the corpus's most common glue: `·t`, `he`, and by
the fourth merge the whole word `·the`. Later merges build up the
domain's own words, in both languages. A sentence it was trained to
expect:

```
  encode: The bike at the stadium statio...            -> 49 bytes -> 10 tokens
     [The] [·bike] [·at] [·the] [·stadium] [·station] [·has] [·loose] [·brakes] [.]
     350 294 349 259 394 298 389 509 510 46
  encode (Swahili): Baiskeli kwenye kituo ...          -> 49 bytes -> 9 tokens
     [Baiskeli] [·kwenye] [·kituo] [·cha] [·uwanja] [·ina] [·breki] [·mbovu] [.]
```

Forty-nine bytes became ten tokens: one per word. The second line is
what the model actually receives. Notice there's nothing about letters
in `509`.

Now the guarantee. Encode-then-decode on held-out messages, Spanish it
has never seen, an emoji and some Japanese:

```
  round trip on held-out + Spanish + emoji + kanji     -> exact
  an emoji and Spanish, never seen                     -> [<f0>] [<9f>] [<9a>] [<b2>] [·e] [s] [t] [<c3>] [<a1>] [·] [en] [·l] [a] [·e] [s] [t] [a] [c] [i] [<c3>] [<b3>] [n]
```

Exact, every time. Unfamiliar text doesn't break a byte-level
tokeniser; it just falls back to small pieces. The emoji is four raw
bytes (shown in hex, because a single byte of it isn't a character on
its own), and `está` is split mid-letter: the `á` is two separate
bytes. A model trained with this tokeniser has to learn that `<c3>`
followed by `<a1>` means `á`. It can, but only if it sees enough of it.

## 3. Compression and the tokeniser tax

The usual summary of a tokeniser is **bytes per token**: how much text
each step of the model covers. Higher means shorter sequences, cheaper
calls and more room in the context window. Training tokenisers with
more and more merges, then measuring on text they didn't learn from:

```
  English (held-out): bytes/token at 25/100/400        -> 1.44  2.37  4.13
  Swahili (held-out): bytes/token at 25/100/400        -> 1.35  2.16  4.37
  Spanish (never seen): bytes/token at 25/100/400      -> 1.09  1.18  1.40
  tokens for the same bytes, Spanish vs English        -> 2.95x as many
  merges actually learned when asked for 800           -> 473
```

Three things to see.

**Compression comes fast, then stops.** A hundred merges more than
doubles the bytes per token. Past about 400 there's nothing left worth
merging: asked for 800, it found only 473 pairs that appear at least
twice. Real tokenisers use 32,000 to 200,000 merges because their
corpora have that much variety.

**Our numbers are flattering.** The held-out lines come from the same
templates as the training lines, so 4.1 bytes per token is better than
honest. Real English with a real tokeniser lands near four characters
a token, and code, numbers and chat logs lower.

**The tokeniser tax is real.** Spanish, absent from training, gets 1.4
bytes per token: about **three times as many tokens** for the same
amount of text. Swahili does fine here only because we put it in the
corpus. With production tokenisers trained mostly on English, many
African and Asian languages pay exactly this tax. Same message, three
times the cost, a third of the context window, and the model sees words
as shards it has to reassemble. When someone compares models across
languages, ask what the tokeniser did first.

## 4. Quirks you can see

Every oddity in this section has caused a real bug somewhere.

```
  'station'                                            -> 3 token(s) [115, 116, 297]  [s] [t] [ation]
  ' station'                                           -> 1 token(s) [298]  [·station]
  ' Station'                                           -> 4 token(s) [32, 83, 116, 297]  [·] [S] [t] [ation]
  ' STATION'                                           -> 8 token(s) [32, 83, 84, 65, 84, 73, 79, 78]  [·] [S] [T] [A] [T] [I] [O] [N]
  ' statoin'                                           -> 4 token(s) [274, 268, 111, 273]  [·st] [at] [o] [in]
```

**The space is part of the word.** `·station` is one token; `station`
at the start of a line is three different ones. To the model these are
unrelated integers until training teaches it otherwise. It's why a
stray trailing space at the end of a prompt can change what comes next:
you've handed the model half a token.

**Case changes everything.** The capitalised and shouted versions share
no tokens with the lowercase one. The model has to learn, separately,
that they mean the same thing.

**Typos cost tokens.** `statoin` falls back to four fragments. A model
can still cope, but noisy user text is longer and stranger than clean
text, and so is anything outside the tokeniser's training data.

Numbers are their own mess:

```
  number '7'                                           -> [·7]
  number '14'                                          -> [·14]
  number '2031'                                        -> [·20] [31]
  number '8841'                                        -> [·88] [41]
  number '88412'                                       -> [·88] [4] [12]
  number '1000000'                                     -> [·100] [0] [0] [0] [0]
```

The chunks depend on which digit pairs were frequent in training, not
on place value. In `88412` the hundreds digit is a token on its own; in
`8841` it's glued to the units. If you wanted a model to add numbers,
this is about the worst input you could give it: the same column lands
in a different position every time. That's why several modern
tokenisers split numbers into single digits, and why "LLMs are bad at
arithmetic" is partly a tokeniser story.

## 5. What gets lost: counting letters from tokens

You've probably seen a big model fail to count the letters in a word.
It's tempting to call that stupidity. Here's a cleaner explanation.

```
  letters hidden inside ' brakes'                      -> 1 token(s) [·brakes]
```

The model never sees `b-r-a-k-e-s`. It sees one integer. To know there's
an `r` inside, it must have *learned the spelling* of token 510 from
context, somewhere in training. Let's measure how hard that is.

We make up words from syllables (`·rarirumbo`, `·kimonge`...), so nobody
has memorised them. A tokeniser learns merges from 6,000 such words. A
deliberately simple model then sees each word only as a **bag of token
counts** and predicts how many `r`s it contains: a linear model, one
weight per token, fitted by ridge regression on 500 words. We test it
on 3,000 new words.

```
     0 merges: tokens/word | exact count | rare        -> 8.53 | 100.0% |  0.0% of test tokens seen < 3 times
    25 merges: tokens/word | exact count | rare        -> 5.45 | 100.0% |  0.0% of test tokens seen < 3 times
   100 merges: tokens/word | exact count | rare        -> 4.31 |  98.7% |  3.9% of test tokens seen < 3 times
       3.5% of test words hold a token the counter never saw; exact on those: 62.9%
   300 merges: tokens/word | exact count | rare        -> 3.78 |  90.7% | 17.1% of test tokens seen < 3 times
      19.0% of test words hold a token the counter never saw; exact on those: 54.8%
  1000 merges: tokens/word | exact count | rare        -> 3.10 |  76.0% | 41.0% of test tokens seen < 3 times
      47.1% of test words hold a token the counter never saw; exact on those: 56.7%
  how the biggest tokeniser sees ' rarirumbo'          -> [·] [rari] [rumbo]
```

With bytes, the task is trivial: the weight on `r` is 1, every other
weight is 0, and it's perfect on every new word. Each round of merges
makes the sequence shorter and the task harder, because the answer now
lives *inside* tokens. At 1,000 merges, sequences are almost three times
shorter, but nearly half the test words contain a token the model never
met in training, and for a token it never met it can only guess.
Exact counts fall from 100% to 76%.

That's the trade a tokeniser makes on a model's behalf: **shorter
sequences in exchange for hiding the characters.** A real LLM is far
more capable than a bag of counts and sees each token in millions of
contexts, so it learns most spellings. But "most" is the point. Rare
tokens, made-up words, names, codes and anything spelled out letter by
letter are exactly where the hidden characters bite. If your task
depends on characters (spelling, rhymes, IDs, counting, string
manipulation), either check how the tokeniser splits your inputs or
give the model a tool that can see letters.

Notice also how the biggest tokeniser split `·rarirumbo`: a lonely
space, then two chunks. The merges that won were inside words, so the
space got left on its own. Merge order is greedy and local; nobody
designed that split.

## What to remember

- A model reads **token IDs**, not text. The tokeniser is trained once,
  frozen, and shapes everything after it.
- **Byte-level BPE** starts from 256 bytes and greedily merges the most
  frequent pair. It can encode anything and decodes exactly.
- **Bytes per token** sets cost and context length. Languages and
  domains missing from the tokeniser's training pay a **tax**, here
  about three times as many tokens.
- **Spaces, case, typos and numbers** produce surprising splits. A
  trailing space or a capital letter really is different input.
- **Tokens hide characters.** Letter-level tasks get harder as tokens
  grow, especially for rare tokens. Check the split before blaming the
  model.

## What to do now

1. Run `lesson.py` and look at `output/tokenisers.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 034, **Sampling, temperature and the shape of a
   distribution**. A model's output is a probability for every token in
   this vocabulary, and the next lesson decides how to pick one.
