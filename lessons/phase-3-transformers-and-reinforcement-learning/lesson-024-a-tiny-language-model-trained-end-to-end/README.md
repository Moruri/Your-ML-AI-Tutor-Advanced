# Lesson 024 - A tiny language model, trained end to end

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 2 | Monday 2026-11-30

> **Goal:** Train a small character- or byte-level Transformer on a toy
> corpus and generate from it.

Time: about 90 minutes to read and run, plus the exercises. Needs
`torch` (from lesson 023); the script runs in about a minute on a
laptop CPU, half of it training.

---

This is the lesson where the pieces become a model. A **language
model** does one thing: given the text so far, give a probability for
every possible next token. Train it to do that well on a lot of text,
then sample from it one token at a time, and it writes. GPT-style
models are exactly this, scaled up.

Ours is small enough to understand completely. The text is the
depot's radio log, generated here by a few lines of Python with rules
we know, so we can do something you can't do with real text: **check
what the model learned**. The tokens are single characters, so it has
to learn to spell before it can do anything else. The model is three
of lesson 023's blocks. We'll measure what simple counting achieves
first, train, watch the loss fall, sample, and then grade the samples
against the rules.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-024-a-tiny-language-model-trained-end-to-end/lesson.py
```

It saves `output/tiny_lm.png`: the training and validation loss
against the counting baselines, and how often the samples follow each
rule. Your exact numbers may differ slightly from these on a
different machine or PyTorch version; the story won't.

## 1. A corpus with rules we know

Every dock holds 15 bikes. The log has two kinds of line:

```
  example                                              -> garden checked in at 5pm with 15 bikes.
  example                                              -> at 11am harbour had 4 bikes, send 11 bikes to harbour.
  example                                              -> library checked in at 10am with 2 bikes.
```

Random choices: the kind of line, one of 12 stations, one of 16
hours, a count from 0 to 15. Everything else follows from **three
rules** that the model will have to discover from examples alone:

- **Agreement**: "1 bike", but "2 bikes" (and "0 bikes").
- **Arithmetic**: "had 4, send 11": the two numbers add up to 15. A
  full dock says "it is full." instead.
- **Copying**: the station named at the start is the one named at
  the end, about 35 characters later.

```
  distinct lines: train / validation (no overlap)      -> 4059 / 451
  characters: train / validation                       -> 191,153 / 21,262
  vocabulary (every distinct character)                -> 36: '\n ,.0123456789abcdefghiklmnoprstuvwy'
```

We keep only distinct lines, and hold out 10% of them, so no
validation line was ever seen in training. **Tokenising** is as
simple as it gets: each of the 36 characters gets a number. Real
models use subword tokens (lesson 033), but nothing else about the
recipe changes.

## 2. What counting can do

Before training anything, how well can you predict the next character
by counting? The loss is **cross-entropy** in nats per character: the
average of -ln(probability given to the character that actually came
next). An n-gram model counts, in the training text, what followed
each run of n-1 characters:

```
  uniform guess: ln(V)                                 -> 3.584
  unigram counts                                       -> 3.063
  bigram counts                                        -> 1.516
  4-gram counts                                        -> 0.365
  8-gram counts                                        -> 0.366
  floor: randomness per line / characters per line     -> 0.185 (8.71 nats / 47.1)
```

- **Uniform**, ln(36) = 3.58: knows nothing. **Unigram**: knows that
  spaces and "e" are common. **Bigram**: knows a comma is followed by a
  space and "k" by "e"; this is already half-way to spelling.
- **4-gram, 0.365**, is strong: three characters of context are
  enough to spell every word and get most of the grammar. And then it
  **stops improving**: the 8-gram is no better. More context means
  rarer contexts, too rare to count. And no fixed window can do the
  copying rule, which needs to look 35 characters back.
- **The floor.** We know exactly how random the generator is: four
  choices per line, 8.71 nats in total, spread over 47.1 characters
  per line, so 0.185 nats per character is the best *any* model can
  do on average. Real text has no known floor, which is what makes it
  hard to know when you're done.

## 3. The model

```
  layers / width / heads / context                     -> 3 / 64 / 4 / 64 characters
  parameters                                           -> 158,052
  loss before training (ln V would be)                 -> 3.766 (3.584)
```

`TinyLM` in `lesson.py` is the whole GPT recipe in 20 lines:

1. **Token embedding**: a table with one 64-number vector per
   character.
2. **Position embedding**: a second table, one vector per position in
   the 64-character window, *learned* rather than sinusoidal (lesson
   022, section 4), added to the token vectors.
3. **Three blocks** from lesson 023, with the causal mask.
4. A **final layer norm** (lesson 023, section 5), then a **linear
   head** giving 36 scores, the **logits**, one per possible next
   character. Softmax turns them into probabilities.

The key trick is that one window of 64 characters gives **64 training
examples at once**: the output at position i predicts character i+1,
and the mask makes sure it can only see characters 0 to i. The target
is just the input shifted by one.

Before training, the loss is 3.77, close to the uniform 3.58. That's
a useful sanity check: a fresh model should know nothing, and if your
starting loss is far *above* ln V, the initial logits are too large.

## 4. Training

AdamW, batches of 32 windows, 1,500 steps, a learning rate that warms
up over 100 steps and then follows a cosine down to zero, gradients
clipped at norm 1. Each step: forward, cross-entropy against the
shifted targets, backward (autograd now), update.

```
  step    0: train (last 50) / validation              -> 3.800 / 3.762
  step  250: train (last 50) / validation              -> 0.341 / 0.327
  step  500: train (last 50) / validation              -> 0.277 / 0.279
  step  750: train (last 50) / validation              -> 0.256 / 0.254
  step 1000: train (last 50) / validation              -> 0.248 / 0.246
  step 1250: train (last 50) / validation              -> 0.245 / 0.244
  step 1499: train (last 50) / validation              -> 0.243 / 0.243
  final: train / validation                            -> 0.243 / 0.243
  training time                                        -> 24 s
  perplexity on validation: exp(loss)                  -> 1.27 characters
```

- **The fast fall** is spelling and grammar: by step 250 it's already
  past the 4-gram (0.327 against 0.365).
- **The slow part**, 0.33 to 0.24, is what no n-gram can do: the
  copying and the arithmetic, which need attention to reach back.
  The figure shows it crossing below every counting baseline and
  levelling out about 0.06 above the floor.
- **Train and validation are the same** (0.243 and 0.243), on lines
  it has never seen. It's learning the rules, not the lines. Exercise
  5 makes it overfit on purpose.
- **Perplexity** is exp(loss): on average, the model is as unsure as
  if it were choosing between 1.27 equally likely characters.

## 5. Sampling

To write, feed in a newline, take the probabilities for the next
character, draw one, append it, and repeat. **Temperature** divides
the logits before the softmax: below 1 sharpens the distribution
(safer, duller), above 1 flattens it. Lesson 034 goes further, with
top-k and nucleus sampling.

```
  -- temperature 1.0, prompted with a newline --
    at 8pm harbour had 5 bikes, send 10 bikes to harbour.
    temple checked in at 16pm with 6 bikes.
    college checked in at 4pm with 1 bike.
    at 7pm bakery had 10 bikes, send 5 bikes to bak
  -- temperature 0.5, prompted with a newline --
    market checked in at 7am with 3 bikes.
    at 6pm stadium had 12 bikes, send 3 bikes to stadium.
    at 9pm harbour had 13 bikes, send 2 bikes to harbour.
    at 12pm college had 6 bikes, send
  -- prompted with 'at 3pm museum had 9' --
    at 3pm museum had 9 bikes, send 6 bikes to museum.
  -- an untrained model, same sampler --
    ylfb | ub.7g0bdg494l1dkl391,291ddf2ai, | o439419 | 9g  u.ib7 iv25f
```

(The last line of each batch is cut off where the sample ran out.)
It writes the log: "1 bike", 5 + 10 = 15, harbour back to harbour.
Give it a prompt and it **completes** it: 9 bikes, so send 6, to the
museum. And at temperature 1 you can see its mistakes: **"16pm"**,
a time that never occurs, because "1" then "6" are each likely given
what came before and nothing in one step says the pair is wrong.
That's the shape of most language model errors: locally plausible,
globally off.

## 6. Did it learn the rules?

Because we wrote the generator, we can grade 400 sampled lines per
temperature with a regular expression:

```
  T=1.0: well formed / agreement / arithmetic / copy   -> 94.5% / 100.0% / 98.3% / 95.0%
  T=1.0: well-formed lines not in the training set     -> 37.6%
  T=0.5: well formed / agreement / arithmetic / copy   -> 99.8% / 100.0% / 100.0% / 99.7%
  T=0.5: well-formed lines not in the training set     -> 21.8%
  a fresh line from the generator would be new         -> 33.9% (6,144 possible lines)
```

- **Well formed**: real stations and hours, the right words in the
  right order. 94.5% at T = 1, 99.8% at T = 0.5. Lowering the
  temperature removes most of the "16pm"-style slips.
- **The rules hold**: agreement 100%, arithmetic 98-100%, copying
  95-100%, measured on the well-formed lines.
- **Is it just copying the training set?** Only 6,144 lines are
  possible, and training saw 4,059 of them, so even a perfect
  generator would produce a line *not* in training only 33.9% of the
  time. The model does 37.6%: it's sampling from the rules, not
  replaying memories. At T = 0.5 it's 21.8%, because a sharper
  sampler prefers the patterns it has seen most.

And where is it still unsure? Loss per character on 300 validation
lines, read one line at a time so the model sees the whole line so
far:

```
  mean loss: first character of a line                 -> 1.456 nats (300 chars)
  mean loss: first digit after 'had '                  -> 2.084 nats (179 chars)
  mean loss: first digit after 'send '                 -> 0.026 nats (169 chars)
  mean loss: first letter after ' to '                 -> 0.019 nats (169 chars)
  mean loss: anything else                             -> 0.139 nats (13365 chars)
```

This is the most useful table in the lesson. The loss is high exactly
where the **generator** was random: which kind of line and station
come next, and the bike count (a uniform count 0-15 would give about
1.92 nats on its first digit; the model is at 2.08). It's almost zero
where the rules decide: the number to send (0.026) and the station to
send it to (0.019). Those two positions are the ones the 4-gram
couldn't do; attention reaches back and does them nearly perfectly.
The remaining gap to the floor is mostly spent being slightly unsure
about genuinely random choices, which no amount of training can fix.

## What to remember

- A **language model** predicts the next token; train with
  **cross-entropy** on text shifted by one, and every position in a
  window is a training example.
- **GPT recipe**: token + position embeddings -> stack of blocks with
  a causal mask -> final norm -> linear head -> softmax.
- **Baselines first**: ln V for a fresh model, n-gram counts for
  "what's easy". Beat the n-grams and you know attention is earning
  its keep.
- **Sample** by drawing one token at a time; **temperature** trades
  variety for safety.
- **Measure the samples**, not just the loss: well-formedness, rules,
  and how much is new versus copied.
- Loss concentrates where the data is genuinely uncertain. Look at
  *where* the loss is, not only its average.

## What to do now

1. Run `lesson.py` and look at `output/tiny_lm.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Tomorrow, lesson 025 makes training efficient on a laptop:
   gradient accumulation, checkpointing and careful batching, so a
   bigger version of this model still learns on a CPU. Lesson 026
   then shrinks a model with quantisation and distillation and
   measures what survives.
