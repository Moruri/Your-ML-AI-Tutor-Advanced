# Lesson 025 - Making training efficient on a laptop

**Phase 3 - Transformers, efficient training and reinforcement learning** | Week 3, Day 3 | Tuesday 2026-12-01

> **Goal:** Use gradient accumulation, checkpointing and careful
> batching so a small model still learns on a CPU.

Time: about 80 minutes to read and run, plus the exercises. Needs
`torch` (from lesson 023); the script takes about two minutes on a
laptop CPU.

---

Lesson 024's model trained in under half a minute. That's the happy
case. Make the model a few times bigger, or the batches longer, and a
laptop pushes back in two ways: **time** (each step gets slower) and
**memory** (each step needs more RAM to remember what it did on the
way forward). Most "I can't train that on my machine" moments are one
of these two, and most of them have a cheap fix.

This lesson is about measuring before fixing. We'll time a training
step and find where it goes, then work through the standard tools:
bigger batches and where they stop helping, **gradient accumulation**,
**activation checkpointing**, batching that doesn't waste work on
**padding**, and **saving a run** so you can stop and resume it
exactly. Same corpus and same model as lesson 024, so every number has
something to compare against.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-3-transformers-and-reinforcement-learning/lesson-025-making-training-efficient-on-a-laptop/lesson.py
```

It saves `output/efficient_training.png` (throughput against batch
size, activation memory, and the resumed run) and a small checkpoint,
`output/run.pt`. **Timings are your machine's own**: expect different
milliseconds, but the same shape. The memory numbers and the "is it
exactly equal?" checks should match.

## 1. Where the time goes

```
  model (lesson 024's)                                 -> 158,052 parameters
  batch 32: forward / backward / optimiser             -> 4.9 / 7.0 / 1.3 ms
  share of the step: forward / backward / optimiser    -> 37% / 53% / 10%
```

A step has three parts. The **forward** pass computes the loss, the
**backward** pass computes a gradient for every weight, and the
**optimiser** updates the weights. Backward is the most expensive
part: for every matrix product on the way forward it does two, one
for the weights' gradients and one to pass the signal further back.
In theory that's twice the forward; here it's 1.4x, because some
forward costs (the embedding lookups, the mask) have no big backward
twin. The optimiser is cheap here because the model is
small; it touches each weight a few times, whatever the batch size.

Now vary the batch:

```
  batch   1: time per step / characters per second     ->    3.2 ms /   20,246
  batch   4: time per step / characters per second     ->    4.4 ms /   58,201
  batch  16: time per step / characters per second     ->    8.6 ms /  119,707
  batch  64: time per step / characters per second     ->   28.8 ms /  142,322
  batch 256: time per step / characters per second     ->   89.2 ms /  183,669
  batch 64 on 1 thread(s): time per step               -> 67.3 ms
  batch 64 on 4 thread(s): time per step               -> 19.2 ms
```

One window takes 3.2 ms; 256 windows take 89 ms, not 820. Small
batches are dominated by fixed costs: launching each operation, the
Python loop, the optimiser. Bigger batches give the CPU's vector units
and threads enough work to fill them, so **throughput** (characters
per second) rises about nine-fold, then flattens: past batch 64 or so
the CPU is busy and bigger only means slower steps. Threads help a lot
(1 to 4 is about 3.5x here); set `torch.set_num_threads` to your
physical core count and leave it. (The two batch-64 timings, 28.8 and
19.2 ms, are the same measurement taken twice: timing on a laptop is
noisy, so repeat anything you plan to act on.)

So the first efficiency rule is boring: **use the biggest batch that
keeps throughput rising**. The catch is memory, which is where the
next two sections come in.

## 2. Gradient accumulation: a big batch, a bit at a time

What does autograd keep between the forward and the backward pass?
Every intermediate it needs for the gradient: the attention scores,
the pre-GELU activations, the layer-norm inputs, and so on. The
script counts it exactly with a hook that sees every tensor saved for
backward:

```
  activation memory, batch 8                           -> 6.5 MB
  activation memory, batch 16                          -> 12.9 MB
  activation memory, batch 64                          -> 51.1 MB
  per window (it scales linearly)                      -> 817 KB
```

Activations grow **linearly with the batch** (and faster with context
length, because attention scores are n x n). The weights don't: this
model is 0.6 MB. On a bigger model, activations are usually what
runs you out of RAM.

**Gradient accumulation** gets a big batch's gradient without a big
batch's memory. Split the 64 windows into 8 micro-batches of 8, call
`backward()` on each one, and *don't* zero the gradients in between:
PyTorch adds them up. Divide each loss by 8 and the sum is exactly the
mean over all 64:

```
  8 micro-batches of 8, each loss / 8                  -> max |difference| 5.6e-09, norm ratio 1.00
  same, forgetting the / 8                             -> max |difference| 1.8e-01, norm ratio 8.00
```

The same gradient (to float rounding) with an eighth of the memory.
Forget the division and you get 8x the gradient; exercise 5 shows why
AdamW hides that bug and SGD wouldn't.

Accumulation is a **memory** tool, not a speed tool. It does the same
arithmetic as the big batch, just in smaller pieces. And a bigger
batch isn't automatically better. Here are three runs that each see
the same 102,400 windows, so they cost the same compute:

```
  batch 16, 1600 steps, lr 3e-3                        -> validation 0.253  (14 s)
  4 x 16 accumulated, 400 steps, lr 3e-3               -> validation 0.292  (12 s)
  4 x 16 accumulated, 400 steps, lr 6e-3               -> validation 0.274  (12 s)
```

On a fixed budget of data, **more, noisier steps beat fewer, cleaner
ones**: the batch-16 run gets 1,600 updates against 400. A bigger
effective batch wants a bigger learning rate (doubling it closes part
of the gap), but it doesn't fully catch up. Use accumulation when you
*need* a certain batch size, because training is unstable without it
or because you're reproducing someone's recipe, not as a default.

## 3. Activation checkpointing: trade compute for memory

The other way to save activation memory is to **not keep them**.
Activation checkpointing (also called gradient checkpointing) wraps
each block so that, on the way forward, it throws away everything
inside the block and keeps only the block's input. On the way back it
runs that block's forward again to rebuild what it needs. One line in
`TinyLM.forward`:

```python
x = checkpoint(b, x, future, use_reentrant=False) if self.ckpt else b(x, future)
```

```
  activation memory, batch 64: plain                   -> 51.1 MB
  checkpointed: saved + block inputs kept              -> 5.7 + 3.0 = 8.7 MB
  gradients: max |plain - checkpointed|                -> 0.0e+00
  time per step, batch 64: plain                       -> 24.6 ms
  time per step, batch 64: checkpointed                -> 26.0 ms
```

Activation memory drops by about 6x (51.1 to 8.7 MB), the gradients
are **identical**, and the step is a little slower because every
block's forward runs twice. In theory that's about a third more work;
on this small model it measured about 6%, because fixed overheads
dominate. The 3.0 MB is the block inputs: the script adds them by
hand, because checkpointing keeps them alive outside autograd's saved
tensors, where the hook can't see them.

Checkpointing and accumulation stack. Together they let a laptop train
models whose plain big-batch step wouldn't fit in RAM.

## 4. Careful batching: don't pay for padding

Lesson 024 trained on **packed** windows: the corpus is one long
string, and every window of 64 characters is full of real text. Many
datasets aren't like that. If each example is a separate line (or a
separate document, or a separate chat), a batch has to be a rectangle,
so shorter examples are **padded** to the longest one in the batch:

```
  line lengths: shortest / median / longest            -> 37 / 51 / 57 characters
  random batches of 32, padded                         -> 15.3% of the work is padding
  bucketed: sort by length, then batch                 -> 0.2%
  random batches, one 400-character line in the data   -> 19.1%
  same, but padded to the dataset's longest line       -> 88.2%
  packed into 64-character windows (lesson 024)        -> 0.0% (every position is a real character)
```

Even with lengths as tidy as these (37 to 57), random batches spend
15% of the compute on padding. **Bucketing** (sort by length, cut into
batches, then shuffle the *batches*) brings it to 0.2%. The real
dangers are in the tails: a single 400-character line poisons its
batch, and the lazy option, padding everything to the dataset's
longest example, wastes 88%. Real text has long tails, so this is not
hypothetical.

Two rules go with padding:

- **Mask it out of the loss.** Set padded target positions to `-100`
  and `F.cross_entropy` skips them (`5 of 16 positions scored` in the
  script's toy example). Otherwise the model is trained to predict
  padding.
- **Mask it out of attention** too (`key_padding_mask` in
  `nn.MultiheadAttention`), so real tokens don't attend to pad tokens.

If your examples can be concatenated, **packing** is best of all:
zero waste. For language modelling it's the standard choice.

## 5. Save, stop, resume: and get exactly the same run

A laptop sleeps, a battery dies, you need the CPU for something else.
A long run should be able to stop and carry on. The script trains 300
steps, saves, carries on 300 steps (the uninterrupted run), then
loads the file into a fresh model and optimiser and runs the same 300
steps again:

```
  checkpoint file: model + optimiser + step + RNG      -> 1.85 MB (model alone 0.60 MB)
  uninterrupted vs resumed: max loss difference        -> 0.0e+00
  first 10 steps: model only (fresh AdamW) vs exact    -> 0.329 vs 0.305
  validation: uninterrupted / resumed / model only     -> 0.282 / 0.282 / 0.279
```

**Bit-for-bit identical.** That needs four things in the file:

1. the **model's** weights (`state_dict`);
2. the **optimiser's** state: AdamW keeps two running averages per
   weight, which is why the file is three times the model;
3. the **step**, so the learning-rate schedule carries on from the
   right place;
4. the **random number generator's** state, so the next batches are
   the ones the uninterrupted run would have drawn.

Save only the model, and resuming restarts AdamW from zero: the loss
jumps (0.329 against 0.305 over the first ten steps) before it
recovers. In this run it recovered fully, and even ended a touch
lower, which is just noise from different batches; the point is that
it's a *different run*, so you can no longer say your result came from
the configuration you wrote down. Bit-for-bit resumes are what make a
long experiment debuggable.

## 6. Budgeting a bigger model

Put it together for a model five times the size: width 128, four
layers.

```
  parameters                                           -> 808,740 (5.1x lesson 024's)
  weights + gradients + AdamW's two moments            -> 12.3 MB (fixed, whatever the batch)
  activations: batch 64, plain                         -> 133.2 MB
  activations: micro-batch 16, plain                   -> 33.4 MB
  activations: micro-batch 16, checkpointed            -> 5.2 MB
  bigger model, 300 steps of 4 x 16, checkpointed      -> validation 0.281 (30 s)
  lesson 024's size, same 300 steps of 4 x 16          -> validation 0.396 (9 s)
```

This is the arithmetic to do before any run. Weights, gradients and
AdamW's two moments are **four copies of the parameters**: 16 bytes
per parameter, 12.3 MB here, fixed. Activations are the part you
control: 133 MB for a plain batch of 64, 5.2 MB with micro-batches of
16 and checkpointing, a 25x cut for the same effective batch. Scale
this model up 100x and that's the difference between fitting in a
laptop's RAM and not.

The bigger model, trained this way, reaches 0.281 in 300 steps where
lesson 024's size only gets to 0.396 on the same steps: more capacity
learns more per step. It costs about 3x the time per step, so whether
it's *worth* it depends on the budget. On this corpus, the small model
given more steps (lesson 024: 0.243) is still the better deal, and
lesson 026 will push that idea further.

## What to remember

- **Measure first.** Time the forward, backward and optimiser; sweep
  the batch size; find where throughput flattens.
- **Activations**, not weights, are usually what fills memory. They
  grow with batch size and context length.
- **Gradient accumulation** gives a big batch's gradient with a small
  batch's memory. Divide each micro-batch's loss by the number of
  micro-batches. It saves memory, not time.
- On a fixed data budget, **more small steps often beat fewer big
  ones**; a bigger batch needs a bigger learning rate.
- **Activation checkpointing** recomputes instead of storing: identical
  gradients, a fraction of the memory, a bit more time.
- **Pad as little as possible**: bucket by length, or pack. Mask
  padding out of the loss and attention.
- **Checkpoint files** need model, optimiser, step and RNG state to
  resume exactly.

## What to do now

1. Run `lesson.py` and look at `output/efficient_training.png`.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next, lesson 026 shrinks the trained model with quantisation
   (fewer bits per weight) and distillation (fewer weights), and
   measures exactly what survives.
