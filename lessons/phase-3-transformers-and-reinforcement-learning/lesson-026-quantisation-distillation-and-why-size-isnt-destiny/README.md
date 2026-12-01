# Lesson 026 - Quantisation, distillation and why size isn't destiny

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 3 | Tuesday 2026-12-01

> **Goal:** Compress a small model and measure what you keep and what
> you lose.

Time: about 90 minutes to read and run, plus the exercises. Needs
`torch` (from lesson 023); the script takes about three minutes on a
laptop CPU, most of it training the teacher and three students.

---

Lesson 024's model stores 158,052 numbers, each as a 32-bit float:
617 KB. Lesson 025 was about fitting training into a laptop. This one
asks the opposite question: once a model is trained, **how much of it
do you actually need?** Two ways to find out:

- **Quantisation** keeps every weight but stores it with fewer bits:
  8, 4, 3, even 2 instead of 32.
- **Distillation** trains a much smaller **student** model to copy a
  bigger **teacher**'s predictions.

Both are how large models end up on phones and laptops. Both can
quietly break things, so we'll measure two ways: the validation loss,
and lesson 024's rule checks on sampled text (is the line well formed,
does the arithmetic add up to 15, is the station copied correctly).
The second turns out to matter: the loss can barely move while the
samples get noticeably worse.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-026-quantisation-distillation-and-why-size-isnt-destiny/lesson.py
```

It saves `output/shrinking.png`: the loss against bits per weight,
and every model's size against its loss. Exact numbers may differ
slightly on your machine; the story won't.

## 1. The teacher

```
  parameters / size at 32 bits                         -> 158,052 / 617 KB
  teacher, float32                                     ->    617 KB | loss 0.243 | well formed 94.5% | arithmetic 94.4% | copy 98.1%
```

Same corpus, same model, same training as lesson 024, and the same
0.243. The three percentages come from 32 parallel streams of sampled
text at temperature 1, split into lines and graded by lesson 024's
`judge`: well formed is the share of all lines; arithmetic and copy
are shares of the well-formed lines the rule applies to. These are
the numbers to protect.

## 2. Quantising one matrix by hand

Take one weight matrix, the first feed-forward layer of the middle
block:

```
  matrix / values                                      -> blocks[1].ffn[0].weight (256, 64) / 16,384
  range / std / share within 3 std                     -> -0.392 to 0.355 / 0.102 / 99.9%
```

Trained weights are small and bunched around zero. The simplest
quantiser, **symmetric round-to-nearest**, uses that:

1. Pick a **scale** s = max|w| / 127 (for 8 bits; 127 is the largest
   positive signed 8-bit number we'll use).
2. Store each weight as the integer round(w / s), between -127 and
   127: one byte instead of four.
3. To use it, multiply back: w is approximately integer x s.

```
  one weight: float / int8 code / back to float        -> -0.02970 / -10 / -0.03083
```

Every weight moves by at most half a step, s / 2. Fewer bits means
bigger steps:

```
  8-bit, one scale per matrix                          -> relative error 0.9%, 1% of weights rounded to 0
  8-bit, one scale per row                             -> relative error 0.5%, 1% of weights rounded to 0
  4-bit, one scale per matrix                          -> relative error 15.8%, 19% of weights rounded to 0
  4-bit, one scale per row                             -> relative error 9.8%, 12% of weights rounded to 0
  3-bit, one scale per matrix                          -> relative error 37.1%, 45% of weights rounded to 0
  3-bit, one scale per row                             -> relative error 22.9%, 28% of weights rounded to 0
  2-bit, one scale per matrix                          -> relative error 94.2%, 95% of weights rounded to 0
  2-bit, one scale per row                             -> relative error 69.2%, 74% of weights rounded to 0
```

At 4 bits there are only 15 levels (-7 to 7), and a fifth of the
weights round to zero. At 2 bits there are three (-1, 0, 1), and the
matrix is mostly zeros. **One scale per row** (per output channel)
helps a lot: the scale is set by the largest weight, and one large
weight anywhere in the matrix otherwise forces big steps on every row.
With a scale per row, each row's steps fit that row. It costs one
extra number per row, which is nothing next to 64 weights.

## 3. Quantising the whole model

Apply that to every 2-D weight matrix: the embeddings, the attention
projections, the feed-forward layers and the head. That's 98.8% of
the parameters; the biases and layer-norm parameters stay in float32.
Sizes include the scales, stored as 16-bit floats:

```
  8-bit, per matrix                                    ->  160 KB, validation loss 0.243
  6-bit, per matrix                                    ->  122 KB, validation loss 0.244
  4-bit, per matrix                                    ->   84 KB, validation loss 0.269
  3-bit, per matrix                                    ->   65 KB, validation loss 0.890
  2-bit, per matrix                                    ->   46 KB, validation loss 5.117
  8-bit, per row                                       ->  164 KB, validation loss 0.243
  6-bit, per row                                       ->  125 KB, validation loss 0.243
  4-bit, per row                                       ->   87 KB, validation loss 0.252
  3-bit, per row                                       ->   68 KB, validation loss 0.408
  2-bit, per row                                       ->   49 KB, validation loss 3.482
```

**8 bits is free**: nearly 4x smaller, no change in the loss. 6 bits is
free too. At 4 bits per row the loss rises a little (0.243 to
0.252), at 3 bits it falls apart, and at 2 bits per matrix the model
is worse than guessing uniformly (ln 36 = 3.58), with per row barely
better. Per row beats per matrix at
every width below 8, and at 3 bits it's the difference between
damaged and broken.

This is **post-training quantisation**: no retraining, no data, a few
lines of code. Now look at the samples:

```
  teacher, 8-bit per row                               ->    164 KB | loss 0.243 | well formed 94.4% | arithmetic 95.0% | copy 98.1%
  teacher, 4-bit per row                               ->     87 KB | loss 0.252 | well formed 82.1% | arithmetic 92.7% | copy 90.8%
```

8-bit: indistinguishable from the original. 4-bit: the loss rose by
4%, but **the share of well-formed lines fell from 94.5% to 82.1%**,
and copying from 98.1% to 90.8%. That's the lesson's warning in one
line. The average loss is dominated by the many easy characters,
which quantisation doesn't hurt; the damage lands on the few
characters that matter for the rules. Always evaluate a compressed
model on what you actually use it for.

Our quantiser only *simulates* low precision: it rounds the weights
and stores them back as floats, which is the right way to measure
quality. Real speed-ups need integer kernels. PyTorch ships one for
`nn.Linear`:

```
  torch int8 kernels (Linear layers): loss             -> 0.243
  forward pass, batch 64: float32 / int8               -> 5.9 / 6.7 ms
```

Same loss, and on this model, *slower*. The matrices are tiny (64 x
256), so converting the activations to integers and back costs more
than the cheaper multiplication saves. On large models, where moving
weights through memory is the bottleneck, int8 and int4 are a big
win. Size and speed are different questions, and both are worth
measuring.

## 4. Distillation: a student a fifth of the size

Quantisation keeps every weight. Distillation asks for fewer weights.
The student is the same design, much narrower and shallower:

```
  student: layers / width / parameters                 -> 2 / 32 / 29,604 (19% of the teacher)
```

The idea (Hinton, Vinyals and Dean, 2015): the teacher knows more than
the data's one right answer. Its full probability distribution says
which mistakes are near misses. **Softening** it with a temperature T
(lesson 024's sampling temperature, applied to the logits) makes those
small probabilities visible:

```
  teacher's next-char probabilities at T=1.0           -> 't' 1.00, 'i' 0.00, 'a' 0.00
  teacher's next-char probabilities at T=2.0           -> 't' 0.92, 'i' 0.02, 'a' 0.01
```

The student's loss mixes the usual cross-entropy on the real next
character with the **KL divergence** from the teacher's softened
distribution: alpha x T^2 x KL + (1 - alpha) x CE, with alpha = 0.5
and T = 2. (The T^2 keeps the soft part's gradients the same size as
the hard part's.) Three students, all the same size:

```
  student, short budget (1500 steps, lr 3e-3)          ->    116 KB | loss 0.285 | well formed 62.5% | arithmetic 13.4% | copy 9.5%
  student from the data (3000 steps, lr 1e-2)          ->    116 KB | loss 0.242 | well formed 97.6% | arithmetic 97.9% | copy 90.7%
  student distilled (3000 steps, lr 1e-2)              ->    116 KB | loss 0.244 | well formed 95.4% | arithmetic 94.9% | copy 85.0%
```

The first student, trained exactly like the teacher, looks like proof
that small models can't do the job: loss 0.285, and it has learned to
spell but not to add (13%) or copy (9.5%, about the 1 in 12 you'd get
by guessing a station). **That's a training budget, not a size
limit.** Give the same 29,604 parameters twice the steps and a higher
learning rate and it matches the teacher: loss 0.242, arithmetic
97.9%, copying 90.7%. The skills that need attention to reach back
across a line (arithmetic, copying) are the last to appear, and they
appear fairly suddenly, so a run stopped too early looks hopeless
when it isn't.

Distillation, on this data, adds nothing: 0.244 against 0.242. That's
the honest result, and it has a reason. Our corpus is clean, plentiful
and generated by simple rules, so the data's one-hot answers already
carry nearly all there is to know. Distillation pays when the student
can't see enough data on its own.

## 5. When distillation pays: little data

Give each student only 300 training lines, 7% of the corpus:

```
  characters in 300 lines                              -> 14,251 (the teacher saw 191,153)
  300 lines, from the data: train / validation loss    -> 0.165 / 0.387
  student from the data, 300 lines                     ->    116 KB | loss 0.387 | well formed 88.6% | arithmetic 98.4% | copy 80.7%
  300 lines, distilled: train / validation loss        -> 0.235 / 0.252
  student distilled, 300 lines                         ->    116 KB | loss 0.252 | well formed 91.0% | arithmetic 92.5% | copy 64.8%
```

Now the difference is large. The student trained on the data alone
**memorises** its 300 lines: train loss 0.165, below lesson 024's
floor of 0.185 (no model can honestly do that on new lines), and
validation 0.387. It has become sure of exactly the stations, hours
and counts it saw. The distilled student is held back by the teacher's
soft targets, which say "any station is about equally likely here",
and its validation loss is 0.252, almost as good as students trained
on all the data.

But look at the rules: the memoriser copies the station better (80.7%
against 64.8%) and does the arithmetic better (98.4% against 92.5%). Distillation
taught the student the *uncertainty* well, which is what the loss
measures. One plausible reason for the rest: the teacher's soft
targets carry its own small mistakes, and with T = 2 they blur the
sharp, deterministic steps that the memoriser learned to copy exactly.
Better loss, not better at everything. This is the measurement habit
of the whole lesson.

## 6. Small and quantised

Stack the two: take the best student and quantise it.

```
  student, 8-bit per row                               ->     32 KB | loss 0.242 | well formed 97.6% | arithmetic 98.4% | copy 91.3%
  student, 4-bit per row                               ->     18 KB | loss 0.258 | well formed 59.8% | arithmetic 88.3% | copy 82.8%
  teacher float32 -> student 8-bit                     -> 19x smaller, loss 0.243 -> 0.242
```

**19 times smaller, and no worse.** 8-bit is free again. 4-bit hurts
the small model more than it hurt the teacher (well formed falls to
59.8%): a model with fewer weights has less redundancy, so each
rounding error matters more. That's a general pattern: compression
methods add up, but not for free, and the smallest models are the
most fragile.

And that's the title. The teacher's 617 KB was never what the task
needed; it was what the first recipe used. Size sets a ceiling, but
on most problems you're nowhere near it, and **training budget, data
and precision decide as much as parameter count**.

## What to remember

- **Quantisation** stores weights as small integers times a scale.
  Symmetric round-to-nearest: s = max|w| / (2^(bits-1) - 1).
- **8 bits is close to free**; 4 bits needs care; below that, simple
  rounding breaks down. **One scale per row** beats one per matrix.
- **Measure what you use**, not just the loss: a 4% rise in loss came
  with a 12-point fall in well-formed samples.
- Simulated quantisation measures quality; **speed needs real integer
  kernels**, and on tiny models they can be slower.
- **Distillation** trains a student on the teacher's softened
  probabilities (temperature T, loss alpha T^2 KL + (1 - alpha) CE).
  It helps most when data is scarce; on plentiful clean data, the
  labels are enough.
- A small model that "can't" do something may just be **undertrained**.
  Rule out the budget before you blame the size.

## What to do now

1. Run `lesson.py` and look at `output/shrinking.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Tomorrow the phase turns to reinforcement learning. Lesson 027,
   **What reinforcement learning is actually optimising**, writes a
   Markov decision process, a return and a policy, and runs a tiny
   grid-world by hand. Lesson 028, **Value methods: Q-learning you can
   debug**, implements tabular Q-learning and watches the value
   function fill in.
