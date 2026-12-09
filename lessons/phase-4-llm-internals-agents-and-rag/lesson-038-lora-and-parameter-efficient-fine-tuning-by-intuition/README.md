# Lesson 038 - LoRA and parameter-efficient fine-tuning, by intuition

**Phase 4 - LLM internals, fine-tuning, agents and advanced RAG** | Week 4, Day 3 | Wednesday 2026-12-09

> **Goal:** Freeze a base model, train a low-rank adapter, and count
> what actually moved.

Time: about 75 minutes to read and run, plus the exercises. Needs only
`numpy` and `matplotlib`, downloads nothing, and the script takes about
twenty seconds on a laptop CPU.

---

Lesson 037 fine-tuned every weight of a tiny model, and for a few
thousand numbers that's fine. Now scale it up. A 7-billion-parameter
model has 7 billion weights to update, Adam keeps two more numbers for
each of them, every task you fine-tune for is another full copy to
store and serve, and every update pulls the model a little further
from what it could do before. Full fine-tuning is the right tool
sometimes, but it's a heavy one.

**LoRA** (low-rank adaptation) is the most common lighter tool, and the
idea fits in a sentence: **leave the big weight matrix alone and learn
a small correction to it, shaped as the product of two thin matrices.**
Today we build it by hand, compare it with full fine-tuning on a task
where we know the right answer, and count exactly what moved.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-4-llm-internals-agents-and-rag/lesson-038-lora-and-parameter-efficient-fine-tuning-by-intuition/lesson.py
```

It saves `output/lora.png`: what full fine-tuning and LoRA changed in
the first layer, and how accuracy depends on the adapter's rank for two
different kinds of task. Everything is seeded, so your numbers should
match these.

## 1. A base model and a new job

Our network is small enough to read: 64 inputs, a hidden layer of 256
with a ReLU, and 16 outputs. Rather than spend the lesson pretraining
it (lesson 024 did that the long way), the base model **is** the
network that defines task A, so it does task A perfectly by
construction. Think of it as a pretrained model that's good at its
old job.

Task B is a new job built so that we **know the right answer**: the
same network with its first weight matrix W1 changed by a correction
that lives in only **four directions** (a rank-4 matrix), 30% of the
size of W1 itself. We get 1,000 labelled examples of B, with a little
noise on the targets, and score on clean test targets:

```
  network                                                -> 64 -> 256 -> 16, 20,752 weights (16,384 in W1)
  labelled examples for task B (noisy targets)           -> 1000 x 16 outputs
  base model error on task A / task B                    -> 0.000 / 0.086
  task B's change to W1: size relative to W1, rank       -> 30%, 4
```

Why build B like that? Because there is good evidence that real
fine-tuning updates are often like this. When researchers measure how
many directions a fine-tuning update really needs, the answer for
large pretrained models is usually small: the model already has the
features, and the new task mostly needs them **recombined**, not
rebuilt. That claim is what LoRA bets on. Section 4 also builds a task
where the bet is wrong.

We score adaptation as the **share of the base model's error removed**
on task B: 0% means no better than doing nothing, 100% means perfect.

## 2. Full fine-tuning

First the heavy tool: Adam on every weight, 600 steps.

```
  weights trained                                        -> 20,752 (100%)
  task B: share of the base model's error removed        -> 52.4%
  task A error after (was 0)                             -> 0.104
  weights that changed by more than 0.001                -> 20,192 of 20,752
```

It learned about half of task B and nearly every weight moved. Task A
got worse, which is expected (the network is now doing a different
job), but it got worse by **more** than the true task B network would
have: 0.104 against the 0.086 that B's own change costs on A. Some of
that movement isn't task B at all.

To see what it is, look at the change to W1 the way lesson 016 looked
at a ratings matrix: as a sum of directions, with **singular values**
saying how much of the change each direction carries.

```
  its change to W1: top 8 singular values                -> 2.62 2.48 2.22 1.89 1.19 1.10 1.08 1.07
  the true change to W1: top 8 singular values           -> 3.93 3.74 3.13 2.67 0.00 0.00 0.00 0.00
  share of its W1 change in the top 4 / 8 directions     -> 39% / 48%
```

The true change has four directions and then nothing. Full fine-tuning
found the four (the first four values stand out), but only part of the
way, and then spread the rest of its effort across **all 64
directions**, each about 1.0. Those 60 extra directions are the model
fitting the noise in 1,000 examples. With 16,384 free numbers in W1
alone it can fit almost anything, so it does. The left panel of the
figure shows this: the true change drops off a cliff after four, full
fine-tuning's change has a long flat tail.

## 3. LoRA

LoRA writes the adapted weight as

```
W = W0 + (alpha / r) * B @ A
```

where W0 is the frozen base matrix (256 x 64), A is r x 64, B is
256 x r, and r is the **rank**, small. Only A and B are trained. Two
details make it work:

- **B starts at zero**, so B @ A is zero and the adapted model is
  *exactly* the base model at step 0. Training starts from what the
  model already does, not from a random perturbation of it. (A starts
  small and random; if both started at zero, neither would ever get a
  gradient: exercise 2.)
- **alpha / r** scales the update so that changing the rank doesn't
  change how big the steps are. We use alpha = 8.

Gradients need one line of chain rule: if G is the gradient for W,
then the gradient for B is (alpha / r) G Aᵀ and for A it's
(alpha / r) Bᵀ G. We put the adapter on W1 only, the matrix that needs
to change. (In a Transformer you choose which matrices to adapt; the
attention projections are the usual choice.)

```
  max output change at step 0 (B starts at zero)         -> 0.0
    method                  trained   share  B error removed  A error, on  A error, off
    full fine-tune           20,752  100.0%            52.4%        0.104             -
    head only (W2, b2)        4,112   19.8%            29.9%        0.063             -
    LoRA rank 1                 320    1.5%            36.4%        0.035         0.000
    LoRA rank 2                 640    3.1%            63.6%        0.058         0.000
    LoRA rank 4               1,280    6.2%            98.9%        0.086         0.000
    LoRA rank 8               2,560   12.3%            97.4%        0.087         0.000
    LoRA rank 16              5,120   24.7%            94.1%        0.090         0.000
    LoRA rank 32             10,240   49.3%            88.7%        0.092         0.000
```

**Rank 4 removes 98.9% of the error with 6% of the weights**, where
full fine-tuning removed 52.4% with all of them. Fewer free numbers
means fewer ways to fit the noise, so the adapter can only spend its
budget on the few directions the data agrees on. Below rank 4 there
isn't enough room for the true change (rank 1 gets 36%, rank 2 64%).
Above it, the extra room goes back to fitting noise, and accuracy
slowly falls again. The best rank is the rank of the change, and you
don't usually know it, so in practice people try a few small values.

Two more columns are worth reading.

**Head only** trains just the output layer, a classic cheap baseline,
and removes only 29.9%. It has more trainable weights than rank-4
LoRA, but they're **in the wrong place**: task B changed what the
first layer computes, and no recombination of the old hidden features
can undo that. Where the adapter goes matters as much as its size.

**A error, off** is the quiet superpower. The base weights never
moved, so switching the adapter off gives back the original model
exactly: error 0.000 on task A, every time. Nothing is forgotten,
because nothing was overwritten. (With the adapter on, task A error is
0.086, which is exactly the cost of B's true change, as it should be.)

## 4. Counting what moved

Compare rank-4 LoRA's change to W1 with full fine-tuning's, and both
with the truth:

```
  rank of the W1 change: LoRA rank 4 / full fine-tune    -> 4 / 64
  cosine with the true change: LoRA 4 / full             -> 0.99 / 0.57
```

A cosine of 0.99 means LoRA recovered the true change almost exactly.
Full fine-tuning's change points only partly the right way (0.57),
because most of it is noise. The left panel shows LoRA's singular
values sitting on top of the true ones.

Now the practical side:

```
  merge W1 + s*B@A once: max output difference           -> 0.0e+00 (no extra cost at inference)
  storage for 10 tasks: full copies (numbers)            -> 207,520
  storage for 10 tasks: one base + rank-4 adapters       -> 33,552
  Adam state, 2 numbers per trained weight: full / LoRA 4 -> 41,504 / 2,560
  one 4096 x 4096 layer: full / rank-8 adapter           -> 16,777,216 / 65,536 (0.39%)
```

- **Merging is free.** B @ A is a matrix the same shape as W1, so you
  can add it in once and serve an ordinary network with no extra work
  per request. Or keep it separate and swap adapters per request: one
  base model in memory, a small file per task or customer.
- **Storage and optimiser memory shrink** with the trainable count.
  For ten tasks we store one base and ten small adapters instead of
  ten full copies, and Adam's extra memory is 16 times smaller. For a
  real layer of 4,096 x 4,096, a rank-8 adapter is 0.39% of the
  weights. This is why people can adapt big models on one modest GPU.
  (LoRA still runs the forward and backward passes through the frozen
  base; what it saves is memory and storage, not most of the compute.)

Finally, the honest part. Task C changes W1 by the **same amount** as
task B, but spread across all 64 directions instead of four:

```
  full-rank task C: error removed by full fine-tune      -> 55.3%
  full-rank task C: LoRA rank 1/2/4/8/16/32              -> 7% / 13% / 23% / 39% / 58% / 67%
  task C: share of the true change in top 4 / 8 / 32     -> 24% / 42% / 91%
```

Now rank 4 removes only 23%, roughly the 24% of the change that fits in
four directions. LoRA's error removal tracks how much of the change its
rank can hold, and climbs slowly with rank (right panel). Rank 4 was
magic for task B and close to useless for task C, with the same
network, the same data size and the same size of change. **LoRA works
exactly as well as the bet that the change is low-rank.** (Full
fine-tuning still struggles on C here because 1,000 noisy examples
aren't enough for 20,752 weights; exercise 4 shows what more data
does.)

In real models, "learn a new style or a narrow skill" tends to be
task B, and small ranks often match full fine-tuning. "Learn a new
language" or "absorb a whole new domain" looks more like task C, and
there higher ranks, more adapted matrices or full fine-tuning earn
their cost.

## What to remember

- **LoRA** freezes W0 and learns W0 + (alpha / r) B A with thin A and
  B. **B starts at zero**, so training starts from exactly the base
  model.
- It bets that the change a task needs is **low-rank**. When the bet
  holds, a tiny adapter can beat full fine-tuning on small data,
  because fewer free numbers means less room to fit noise.
- **Rank** is a dial between too little room for the change and too
  much room for noise. **Placement** matters as much: weights in the
  wrong layer can't fix a change made elsewhere.
- The base never moves: switch the adapter off and the old model is
  back **exactly**. Adapters are small to store, cheap in optimiser
  memory, and **merge** into W for free at inference.
- When the change is spread across many directions, small ranks
  capture only the part that fits, and full fine-tuning or larger
  ranks are worth their cost. **Count what moved** to find out which
  case you're in.

## What to do now

1. Run `lesson.py` and look at `output/lora.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 039, **Preference data and alignment at a small
   scale**. So far we've trained models on right answers. Next we
   train them on *which of two answers people preferred*, and look
   hard at what that can and can't fix.
