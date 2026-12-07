# Lesson 034 - Sampling, temperature and the shape of a distribution

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 1 | Monday 2026-12-07

> **Goal:** Compare greedy, temperature, top-k and nucleus sampling,
> and measure repetition and diversity.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes a few
seconds on a laptop CPU.

---

Lesson 033 turned text into token IDs. Now the other end. When a
language model "writes", what it actually produces at each step is a
**probability for every token in its vocabulary**. Something outside
the model then has to pick one, append it, and ask again. That
something is the **decoding rule**, and it's a choice you make, not the
model.

It matters more than people expect. The same model can loop like a
broken record, write sensibly, or babble, depending only on the rule.
The "temperature" slider in every chat playground is one of these
rules. So are the `top_k` and `top_p` settings you'll see in every
inference API this phase. Today we take them apart, one distribution at
a time, then measure what they do to whole passages.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-034-sampling-temperature-and-the-shape-of-a-distribution/lesson.py
```

It saves `output/sampling.png`: how temperature reshapes one
distribution, the diversity-against-quality curve for three families of
rules, and fitting a temperature on held-out text. Everything is
seeded, so your numbers should match these.

## 1. One distribution, five ways to pick

Start with a single step. Suppose a model has read "the bike at the"
and returns these **logits** (scores; the softmax turns them into
probabilities). They're made up, but shaped like real ones: a clear
favourite, a few good options, and a long tail of nonsense.

```
  a made-up next-word distribution for 'the bike at the ...'
                                  station   market hospital     dock    river  library     moon   banana  entropy  kept
  T = 1 (the model as trained)      0.414    0.168    0.138    0.092    0.051    0.046   0.0046   0.0017   2.58 b   12
  T = 0.5 (sharper)                 0.731    0.121    0.081    0.036    0.011    0.009   0.0001   0.0000   1.38 b   12
  T = 2 (flatter)                   0.229    0.146    0.132    0.108    0.080    0.076   0.0242   0.0147   3.21 b   12
  greedy                            1.000    0.000    0.000    0.000    0.000    0.000   0.0000   0.0000   0.00 b    1
  top-k, k = 3                      0.575    0.234    0.191    0.000    0.000    0.000   0.0000   0.0000   1.41 b    3
  top-p, p = 0.9                    0.455    0.185    0.152    0.102    0.056    0.050   0.0000   0.0000   2.16 b    6
  T = 1: chance of 'moon', 'banana' or 'seventeen'     -> 0.73%
```

Read it a row at a time.

**Temperature** divides the logits by T before the softmax:
p_i proportional to exp(z_i / T). At **T = 1** you get the model's own
distribution. **T below 1** sharpens it: `station` goes from 41% to 73%
and the tail all but vanishes. **T above 1** flattens it towards
uniform: `moon` becomes five times more likely. Entropy, the number of
bits of surprise per pick, tracks this directly (1.38, 2.58, 3.21
bits). Notice what temperature *doesn't* do: all twelve words keep a
non-zero chance at any finite T. It reshapes; it never removes.

**Greedy** always takes the top word. It's what T does as it goes to
0: zero entropy, no randomness, the same answer every time.

**Top-k** keeps the k most likely words and renormalises. With k = 3
only `station`, `market` and `hospital` survive. **Top-p** (nucleus
sampling) keeps the *smallest* set of words whose probabilities add up
to at least p. With p = 0.9 that's six words here, and the nonsense
tail is cut off. The difference between them is in the next section:
top-k always keeps k words, top-p keeps however many it takes.

Last line: at T = 1, the three absurd words together carry 0.73%. Tiny
for one step. Hold that thought until section 5.

## 2. A small model to sample from

To see rules at work on whole passages we need a model that produces a
distribution at every step. Phase 3's Transformer would do, but a
**word-level trigram model** is enough, trains instantly, and makes
every probability easy to trace. It predicts the next word from the
previous two, mixing three estimates so nothing is ever impossible:

    P(c | a, b) = 0.7 P_tri(c | a, b) + 0.2 P_bi(c | b) + 0.1 P_uni(c)

It's trained on 1,500 help-desk messages, the same world as lesson 033,
with 150 held out:

```
  training / held-out words, vocabulary                -> 17,956 / 1,943, 124 words
  perplexity: uniform over the vocabulary              -> 124
  perplexity: trigram model on held-out text           -> 2.43
  top next words after "at the"                        -> hospital 0.10  market 0.09  bus 0.08  stadium 0.08  airport 0.08  library 0.08
  entropy after "at the" / after "the bike"            -> 4.32 bits / 1.08 bits
  words kept after "at the": top-k 5 / top-p 0.9       -> 5 / 15
  words kept after "the bike": top-k 5 / top-p 0.9     -> 5 / 2
  words kept after "charged twice": top-k 5 / top-p 0.9 -> 5 / 1
```

**Perplexity** is exp(average negative log-likelihood per word): the
number of words the model is effectively choosing between. A uniform
guess over the vocabulary is 124. Our model's 2.43 is low because the
messages are templated and predictable; real text with a real model
sits higher. That's fine for today: what matters is the *shape* of the
distribution at each step, and it varies a lot.

After "at the", eleven places are all plausible and the model spreads
its bets: 4.32 bits. After "the bike", almost everything is "at the":
1.08 bits. Look at the last three lines. **Top-k with k = 5 keeps five
words no matter what**: after "at the" it throws away six perfectly
good places, and after "charged twice" it keeps four words that make no
sense. **Top-p adapts**: fifteen words when the model is unsure, one
when it's certain. That adaptivity is the whole argument for nucleus
sampling.

## 3. Same prompt, different rules

Same model, same prompt ("the bike"), same random seed, thirty words
each:

```
  greedy                 the bike at the hospital station is full but the dock is empty . the app says the hospital station is full but the dock is empty . the app says the
  T = 0.5                the bike at the airport because it makes a loud noise . the airport was clean . i left the bike at the bus terminal station is empty this morning . the
  T = 1.0                the bike at the airport after work again today ? the stadium was . the airport to the stadium station is empty . i left the bike at why was i charged
  T = 1.5                the bike day . airport . the the missing is full to the , the a ride from the market every day , day bike empty last night you why was is
  T = 3.0                the bike no expensive . . the tyre museum station makes very thank , this ? thank but to my for hall ? bikes pedal none my i you will please river
  top-k, k = 5           the bike at the airport because it will not unlock . why was clean last night ? my ride from the museum because it is missing a pedal the ride to the
  top-p, p = 0.9         the bike at the airport again today ? the dock is full but the dock is empty . why was i charged twice for a ride from the university was slow every
  top-p 0.9 at T = 1.5   the bike because it airport . the station has no lights the river , the a ride from the market every day , dock says the museum on you was send more
```

**Greedy loops.** It finds the single most likely path, and the most
likely thing after "...the dock is empty ." is "the app says the
hospital station is full but the dock is empty ." again. Every greedy
continuation of a fixed context is identical, so once a cycle closes
it runs forever. Big models loop less, but they loop for exactly this
reason, and it's why plain greedy decoding is rarely used for open
text.

**Low temperature (0.5)** reads like the training data: fluent, safe,
a little repetitive. **T = 1** is the model as trained: mostly fine,
with seams ("the stadium was ." and "i left the bike at why was i
charged") wherever it sampled a tail word. **T = 1.5 and 3** dissolve
into word salad.

**Top-k and top-p** at T = 1 keep the variety of sampling and cut most
of the seams. And the last line is a trap worth remembering:
**temperature is applied before the nucleus is chosen.** At T = 1.5 the
distribution is flatter, so the top 90% includes many more words, and
the filter barely helps. Settings interact; "top-p 0.9" means very
different things at different temperatures.

## 4. Measuring it

Reading samples gives you a feel. To compare rules you need numbers.
We draw 100 samples of 40 words from five different prompts and
measure four things:

- **repetition**: the share of three-word sequences in a sample that
  already appeared earlier *in that sample*. Loops score high.
- **diversity**: distinct two-word sequences across all 100 samples,
  divided by the total. One answer repeated 100 times scores near 0.
- **familiar**: the share of generated three-word sequences that occur
  somewhere in the training text. A rough proxy for "makes local
  sense". It isn't quality, but it falls fast when output turns to
  salad.
- **novel**: the share of complete generated sentences that *aren't*
  copied word for word from training.

```
  rule                      repetition  diversity  familiar   novel
  greedy                         49.0%       1.0%    100.0%    0.0%
  T = 0.5                        11.9%       5.0%     99.1%   89.6%
  T = 1.0                         5.1%      14.7%     79.0%   97.2%
  T = 1.5                         0.7%      38.5%     34.4%  100.0%
  T = 3.0                         0.0%      73.2%      3.2%  100.0%
  top-k, k = 5                    8.2%       6.3%     95.6%   93.7%
  top-p, p = 0.9                  7.7%       6.3%     95.7%   96.9%
  top-p 0.9 at T = 1.5            1.2%      31.0%     41.3%  100.0%
```

**Greedy is perfectly familiar and perfectly useless**: half its
trigrams are repeats, 1% diversity, and not one new sentence. **High
temperature is perfectly novel and perfectly useless**: 100% new
sentences, and 3% of them make local sense. Neither extreme number is
a goal. You want to be somewhere in between, and where depends on the
job.

The interesting rows are the middle ones. **Top-p 0.9 nearly matches
T = 0.5 on familiarity (95.7% against 99.1%) while writing more new
sentences (96.9% against 89.6%)** and repeating itself less. Plain
T = 1 is more diverse still, but one trigram in five is something the
training data never contained: those are the seams from section 3.

The middle panel of `output/sampling.png` sweeps each family across
its setting (T from 0.3 to 3, k from 1 to 25, p from 0.3 to 0.99) and
plots diversity against familiarity. Be honest about what it shows: on
this model the three families trace **almost the same curve**. No rule
escapes the trade-off; each one is a different dial for moving along
it. Top-k and top-p simply make it hard to dial into the bad far end,
and top-p spends its randomness where the model is genuinely unsure
(section 2). With large models the curves separate more, which is why
top-p (often with a mild temperature) became the default. But "pick a
point on the curve that suits the task" is the lesson that transfers.

A rough guide:

| Job | Typical choice | Why |
|-----|----------------|-----|
| Extraction, classification, code, SQL | greedy or T near 0 | One right answer; variety is a bug |
| Help-desk replies, summaries | top-p 0.9, T 0.3-0.7 | Fluent, stays close to the source |
| Brainstorming, varied wording | top-p 0.95, T 0.8-1.0 | Variety is the point |
| Sampling many answers to vote or rerank | T near 1 | You need genuinely different candidates |

## 5. The tail and the thermostat

Back to that 0.73%. Rare words are rare *per step*, but an answer has
many steps. Using held-out text, here's how much probability sits
outside the top-p 0.9 nucleus on an average step, and what that
compounds to:

```
  mass outside the top-p 0.9 set, average per step     -> 0.092
  chance of at least one tail word in 1 word(s), T = 1 -> 9.2%
  chance of at least one tail word in 10 word(s), T = 1 -> 61.8%
  chance of at least one tail word in 40 word(s), T = 1 -> 97.9%
  chance of at least one tail word in 200 word(s), T = 1 -> 100.0%
  measured: T = 1 samples of 40 words with a tail word -> 97.0%
```

About 9% per step sounds harmless. Over a 40-word answer, plain
sampling at T = 1 picks at least one tail word in **97%** of samples,
and the measurement agrees with the one-line formula 1 - (1 - 0.092)^40.
A 200-word answer essentially always contains one. That's the
mechanism behind a lot of "it was fine and then said something
bizarre": not a decision, just a long walk through a distribution with
a fat tail. Truncation (top-k, top-p) exists to cut that tail off
before the walk starts.

Finally, the **thermostat**. Is T = 1 the "right" temperature? Only if
the model's probabilities are **calibrated**, meaning that things it
calls 70% likely happen about 70% of the time. You can check that the
same way you'd tune any knob: pick the T that gives the lowest
perplexity on held-out text.

```
  held-out perplexity at T = 0.5 / 1.0 / 2.0           -> 2.36 / 2.43 / 6.62
  temperature that best fits held-out text             -> 0.7 (perplexity 2.24)
  same, overconfident model (100 lines, ~no smoothing) -> 1.6 (perplexity 3.65 -> 2.97)
```

Our smoothed model is **underconfident**: the unigram part of the mix
spreads probability over words that never follow. Sharpening to
T = 0.7 fits held-out text better (2.43 down to 2.24). A model trained
on only 100 lines with almost no smoothing is the opposite:
**overconfident**, it puts nearly all its mass on the few continuations
it saw and is shocked by everything else. It wants T = 1.6 (3.65 down
to 2.97). That's **temperature scaling**, the standard one-parameter
fix for calibration, applied to a language model. Large models after
preference tuning (lesson 039) are often miscalibrated in exactly this
way, so "T = 1 is the honest setting" is an assumption worth testing,
not a law.

Keep the two uses of temperature apart: *fitting* T on held-out text is
about honest probabilities; *choosing* T for generation is about where
you want to sit on section 4's curve. They're different questions and
they often have different answers.

## What to remember

- A model outputs a **distribution**; the **decoding rule** picks the
  token. Same model, different rule, very different text.
- **Temperature** reshapes (T < 1 sharpens, T > 1 flattens) but never
  removes a token. **Greedy** is the T -> 0 limit and **loops**.
- **Top-k** keeps a fixed number of tokens; **top-p** keeps the
  smallest set covering p of the mass, so it **adapts** to how sure the
  model is. Temperature is applied first, so the settings interact.
- Measure decoding with **several numbers** (repetition, diversity, a
  sense check, novelty). Every rule trades diversity against staying
  sensible; choose the point for the job.
- Small per-step tail mass **compounds** over long outputs. Truncation
  cuts the tail.
- Whether T = 1 is right depends on **calibration**. Fit it on held-out
  text if you need honest probabilities.

## What to do now

1. Run `lesson.py` and look at `output/sampling.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 035, **KV cache and why inference is a memory
   problem**. In a Transformer, every step of today's decoding loop
   would recompute attention over the whole prefix; next time we stop
   doing that.
