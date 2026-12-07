# Lesson 034 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_034
cp lessons/phase-4-llm-internals-agents-and-rag/lesson-034-sampling-temperature-and-the-shape-of-a-distribution/lesson.py my_work_034/
cd my_work_034
python lesson.py
```

A full run takes a few seconds. The useful pieces: `softmax(z, T)`,
`greedy(z)`, `top_k(z, k, T)` and `top_p(z, p, T)` turn logits into the
distribution you sample from, `model.logits(a, b)` gives the trigram
model's logits after word IDs `a, b`, `IDX` and `VOCAB` map words to
IDs and back, `generate(rule, prompt, n, seed)` writes a sample, and
`measure(rule)` returns repetition, diversity, familiar and novel.

---

## 1. Three logits by hand

A model returns logits `[2, 1, 0]` for the words `dock`, `station` and
`moon`. Use e^1 = 2.718 and e^2 = 7.389.

a) Give the probabilities at T = 1.
b) And at T = 0.5? (Hint: that's the same as logits `[4, 2, 0]`;
   e^4 = 54.6.)
c) Which words does top-p 0.8 keep at T = 1, and with what
   probabilities after renormalising? And at T = 0.5?

<details>
<summary>Check yourself</summary>

a) 7.389 + 2.718 + 1 = 11.107, so **0.665, 0.245, 0.090**.

b) 54.6 + 7.389 + 1 = 62.99, so **0.867, 0.117, 0.016**. Halving T
squared every probability ratio: `dock` was 2.7 times `station`, now
it's 7.4 times.

c) At T = 1, `dock` alone is 0.665, short of 0.8; adding `station`
reaches 0.910. Keep two: **0.731 and 0.269**. At T = 0.5, `dock` alone
is already 0.867, so top-p keeps one word and **becomes greedy**. That's
section 3's interaction in reverse: lowering T shrinks the nucleus.

</details>

---

## 2. The long walk

A chat model's answers average 300 tokens. With the settings in
production, about 2% of each step's probability sits on tokens you'd
call nonsense in context.

a) Roughly what share of answers contain at least one nonsense token?
b) How small would the per-step nonsense mass have to be for fewer than
   10% of answers to contain one?
c) Name two ways to get there that don't need retraining.

<details>
<summary>Check yourself</summary>

a) 1 - 0.98^300 = 1 - e^(300 x ln 0.98), about 1 - e^(-6.06): **about
99.8%**. Nearly every answer.

b) Solve 1 - (1 - m)^300 < 0.1: m < 1 - 0.9^(1/300), about **0.00035,
or 0.035% per step**. Sixty times smaller.

c) **Truncate the tail** (top-p, top-k, or min-p from exercise 5), or
**lower the temperature**, which shrinks the tail's share before
sampling. Both trade away some diversity, which is the curve from
section 4 again.

</details>

---

## 3. Diagnose the settings

Each team describes a problem. Say what the decoding rule is doing and
what you'd change.

a) A support bot extracts the refund amount from an email. Asked twice
   about the same email it sometimes gives different amounts. It runs
   at T = 0.9, top-p 0.95.
b) A summariser at T = 0 sometimes ends with the same sentence three
   times.
c) "For creative copy we set T = 2 and top-p 0.9 to keep it safe. It's
   still gibberish."
d) A team samples five answers to a maths question and takes a majority
   vote. All five answers are always identical, and the accuracy is no
   better than a single answer. They run at T = 0.

<details>
<summary>Check yourself</summary>

a) **Sampling where there's one right answer.** Extraction should be
greedy (T = 0). Randomness here is pure risk. Better still, ask for a
structured field and validate it.

b) **Greedy looping** (section 3). Use light sampling (T 0.3-0.5 with
top-p) or a repetition penalty (exercise 4), and cap the length.

c) **Temperature comes first.** At T = 2 the distribution is so flat
that the top 90% contains a lot of junk, so the nucleus filter keeps
it (the "top-p 0.9 at T = 1.5" row). Lower T to around 1, or use a
rule defined relative to the top token (min-p, exercise 5).

d) **No randomness, no votes.** At T = 0 every sample is the same, so
the vote is one answer five times. Voting (self-consistency) needs
genuinely different candidates: sample at T around 0.7-1.

</details>

---

## 4. Hands-on: a repetition penalty for greedy

Greedy looped at 49% repetition. A common fix is a **repetition
penalty**: before choosing, subtract a constant from the logits of
every word that appeared in the last 20 words.

1. Write `generate_pen(rule, prompt, n, seed, pen)` that does this, and
   point `measure` at it (the simplest way: temporarily rebind
   `generate`).
2. Predict, then measure greedy with `pen` = 0, 0.5, 1, 2 and 4. What
   happens to repetition, to novelty and to familiarity?
3. Read the greedy sample from "the bike" at pen = 2. Is it better?
   What does the penalty do to a word like "the"?

<details>
<summary>What you should see</summary>

Repetition falls fast: about 49% -> 26% -> 18% -> 5% for pen 0 to 2,
and novelty jumps from 0% because the loop breaks into new sentences
("...the dock will not unlock . thank you , the ride to the river was
clean..."). At pen = 4 repetition creeps back up (about 12%) and
familiarity starts to drop (about 97%): the penalty is now pushing the
model off words it genuinely needs. "the", "." and "bike" appear in
almost every sentence, and a big penalty treats their necessary
reappearance as a loop. Diversity across samples barely moves (1-2%),
because it's still greedy: the same prompt still gives the same
answer. A repetition penalty fixes loops, not variety.

</details>

---

## 5. Hands-on: min-p, a nucleus that ignores the thermostat

**Min-p sampling** keeps every token whose probability is at least
`min_p` times the top token's probability, then renormalises.

1. Write `min_p(z, mp, T=1.0)` in three lines.
2. Apply it with `mp = 0.1` to section 1's made-up distribution. How
   many words survive? Then count the survivors after "at the", "the
   bike" and "charged twice" in the trained model, as section 2 does
   for top-k and top-p.
3. Measure `min_p(z, 0.1, T)` at T = 1.0 and T = 1.5, and compare with
   the "top-p 0.9 at T = 1.5" row. Predict first.

<details>
<summary>What you should see</summary>

Six words survive on the made-up distribution (the same six as top-p
0.9), and in the trained model it keeps about 16 after "at the" and
just one after "the bike" and "charged twice". It adapts, like top-p.
The difference shows at high temperature: min-p 0.1 at T = 1.5 stays
around 93% familiar, while top-p 0.9 at T = 1.5 fell to about 41%.
Flattening raises the tail, which top-p dutifully includes to reach
its 90%, but min-p's threshold is relative to the top token, so most of
the tail stays out. That's why min-p is popular with people who like
higher temperatures.

</details>

---

## 6. Optional puzzle: greedy isn't the most likely sentence

Greedy picks the most likely *word* at each step. Show that this need
not give the most likely *sequence*.

Build a two-step example by hand: a first word with two options, and
for each, a distribution over the second word, such that greedy's
two-word sequence has a lower joint probability than another one.
Then say what **beam search** (keep the best few partial sequences,
not just one) would do on your example, and why chat models still
mostly sample instead.

<details>
<summary>One answer</summary>

First word: `the` 0.6, `a` 0.4. After `the`, the second word is spread
over three options at 0.34, 0.33, 0.33. After `a`, `bike` is 0.9.
Greedy takes `the` and then its best option: 0.6 x 0.34 = **0.204**.
But `a bike` is 0.4 x 0.9 = **0.36**. Greedy committed early to a word
whose follow-ups were all mediocre.

A beam of width 2 keeps both `the` and `a` after step one and finds
`a bike`. Beam search is great when there's one correct output
(translation, speech recognition, structured outputs). For open-ended
text, though, the most likely sequence is often bland and repetitive
(it shares greedy's taste for loops), and you want variety. So chat
models usually sample with top-p and a moderate temperature instead.

</details>
