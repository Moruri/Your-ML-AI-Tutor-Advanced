# Lesson 024 - Exercises

Three quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy `lesson.py` somewhere
of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_024
cp lessons/phase-3-transformers-and-reinforcement-learning/lesson-024-a-tiny-language-model-trained-end-to-end/lesson.py my_work_024/
cd my_work_024
python lesson.py
```

Each run takes about a minute.

---

## 1. Cross-entropy by hand

a) The model gives the correct next character probability 0.9. What
   is the loss for that character? And for probability 0.5, and 0.01?
b) The final validation loss is 0.243 nats per character. What
   probability would the model have to give the right character *every
   time* to score that?
c) Why is the average of -ln(p) a better training signal than the
   share of characters it gets right?

<details>
<summary>Check yourself</summary>

a) -ln(0.9) = 0.105, -ln(0.5) = 0.693, -ln(0.01) = 4.6. Confident
mistakes are punished hard.

b) exp(-0.243) = 0.78. In reality it's nearly 1 on most characters
and much lower on the random ones (section 6), which averages to the
same loss.

c) Accuracy only changes when the top choice flips, so it gives no
signal for "more sure of the right answer". Cross-entropy rewards
every bit of probability moved towards the truth, and it's what makes
the samples honest: a model trained this way spreads its probability
like the data does, which is what you want to sample from.

</details>

## 2. Why can't counting copy?

The 8-gram was no better than the 4-gram, and neither can follow the
copying rule.

a) To predict the station after "send 11 bikes to ", how far back does
   a model need to look?
b) Roughly how many distinct contexts would an n-gram with that much
   context have to count, and how many times would each appear in
   190,000 characters?
c) How does attention get around this?

<details>
<summary>Check yourself</summary>

a) Back to the station after "at 11am ", about 35 characters.

b) With a 35-character context, almost every context in the training
text is unique, and validation contexts have mostly never been seen:
the counts are 0 or 1. Counting needs contexts to repeat, and long
contexts don't.

c) Attention doesn't need the exact context to have been seen. It
learns a *rule* for where to look ("find the word after the time")
and copies whatever is there, so it works for every station and
every line, seen or not. That's the 0.019 nats on the station after
" to ".

</details>

## 3. Temperature at the extremes

a) What happens to the samples as the temperature goes towards 0?
   Would every line be the same?
b) And as it goes very high?
c) At T = 0.5 only 21.8% of the lines were new, below the 33.9% a
   perfect generator would give. Is low temperature a free lunch?

<details>
<summary>Check yourself</summary>

a) T -> 0 is greedy decoding: always take the most likely
character. Given the same prompt it always writes the same thing, so
yes, starting from a newline you'd get one line over and over (or a
short repeating cycle): the most likely station, hour and count.

b) T -> infinity flattens every distribution towards uniform, and the
output becomes the untrained model's gibberish.

c) No. Low temperature buys correctness (99.8% well formed) by
giving up diversity: it over-produces the most common patterns and
under-produces rare ones. Whether that's right depends on the job:
for a log parser's test data you want the real spread, for an answer
to a question you might want the safest line.

</details>

## 4. Hands-on: a shorter memory

Set `CTX = 16` (the window, and with it the position table). The
per-character table at the end of section 6 reads whole lines, which
are longer than 16, so delete that part of the copy.

**Predict**: which rules survive? What happens to the "lines not in
the training set" number?

<details>
<summary>What you should see</summary>

```
  final: train / validation                            -> 0.394 / 0.383
  T=1.0: well formed / agreement / arithmetic / copy   -> 85.8% / 100.0% / 12.4% / 10.5%
  T=1.0: well-formed lines not in the training set     -> 75.5%
  T=0.5: well formed / agreement / arithmetic / copy   -> 99.8% / 100.0% / 23.6% / 9.3%
  T=0.5: well-formed lines not in the training set     -> 91.0%
```

Spelling, grammar and agreement survive: they only need a few
characters. **Arithmetic and copying collapse.** "had 9 bikes, send "
is 18 characters, so when the model writes the number to send, the
count is already out of its window; the station is even further
back. Copying falls to 9-10%, about the 1 in 12 of guessing a
station. And "new lines" jumps to 75-91%: not creativity, but
mistakes, since a line that breaks the rules can't be in the training
set. The validation loss, 0.383, is about where the 4-gram was: with
too little context, a Transformer is an expensive n-gram.

</details>

## 5. Hands-on: train on 400 lines

Keep only 400 training lines: change the split to
`lines[n_val:n_val + 400]`. Validation stays the same 451 lines.

**Predict**: will the model memorise its 400 lines, or still learn
the rules?

<details>
<summary>What you should see</summary>

```
  final: train / validation                            -> 0.225 / 0.263
  T=1.0: well formed / agreement / arithmetic / copy   -> 91.5% / 100.0% / 95.7% / 97.3%
  T=1.0: well-formed lines not in the training set     -> 85.2%
  T=0.5: well formed / agreement / arithmetic / copy   -> 100.0% / 100.0% / 100.0% / 99.1%
  a fresh line from the generator would be new         -> 93.5% (6,144 possible lines)
```

Both, a little. A gap opens between train (0.225) and validation
(0.263). The training loss is even lower than the full model's 0.243,
on ten times less data: it has started to remember specific lines.
The new-line rate, 85.2% against the 93.5% a perfect generator would
give, says the same. But the rules are still learned almost as well,
because they're simple and every one of the 400 lines shows them. On
real text the rules are endless and subtle, which is why language
models need so much data, and why the train/validation gap is the
number to watch.

</details>

## 6. Optional puzzle: the floor

Section 2 says no model can average below 0.185 nats per character.

a) Where does 8.71 nats per line come from? (The kind of line is
   chosen with probability 0.7 / 0.3.)
b) Why divide by characters per line, and why is that only an
   average floor?
c) The model reaches 0.243. Where, according to section 6, is most of
   the gap?

<details>
<summary>Check yourself</summary>

a) The entropy of each independent choice, added up: the line kind,
-(0.7 ln 0.7 + 0.3 ln 0.3) = 0.61; the station, ln 12 = 2.48; the
hour, ln 16 = 2.77; the count, ln 16 = 2.77. Total 8.64. The lesson
measures the split on the de-duplicated lines instead, where it's
nearer 58 / 42 (the "at ..." lines repeat more often, so more of them
were dropped as duplicates), which gives 8.71. Every other character is fixed by the rules, so carries
no information.

b) The loss is averaged per character, so the total uncertainty per
line is spread over its 47.1 characters. Lines vary in length (and
which positions carry the randomness), so it's a floor on the
average, not on every character.

c) In the characters that are genuinely random: the first character
of a line (1.456 nats) and the first digit of the count (2.084 against
about 1.92 for a perfect model). The model isn't quite calibrated
there: it's slightly too sure of some stations and counts. The
rule-bound characters are already nearly free.

</details>
