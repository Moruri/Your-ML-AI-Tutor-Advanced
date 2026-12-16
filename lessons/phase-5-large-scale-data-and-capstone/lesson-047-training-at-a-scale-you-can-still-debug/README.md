# Lesson 047 - Training at a scale you can still debug

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 2 | Wednesday 2026-12-16

> **Goal:** Shard a dataset, train in stages, and checkpoint so a crash
> doesn't throw the work away.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy` and `matplotlib`, downloads nothing, and
the script runs in under ten seconds on a laptop CPU.

---

Lessons 045 and 046 were about reading data that won't sit still in
memory. Today we train on it. Long training runs have their own way of
going wrong, and it's rarely dramatic. One row with a missing value
turns every weight into NaN, and you find out four hours later. The
machine reboots for an update at 03:00 and takes the first three hours
of the run with it. The loss jumps at step 40,000, and the only way to
see that step again is to start over from step 0 and wait.

None of these is a modelling problem. They're bookkeeping problems, and
the fix is the same habits whether the run takes ten seconds or ten
days: data in **shards** you can check one at a time, training in
**stages** that each prove something before you spend more, and
**checkpoints** that hold everything the run needs to carry on as if
nothing happened. Today we train a small classifier on eight weeks of
Mji Bikes rides, the question being "will this ride last more than 20
minutes?", and practise all three. The run is small enough to finish
in under a second, so we can crash it on purpose, resume it, and check
the result down to the last bit.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-047-training-at-a-scale-you-can-still-debug/lesson.py
```

The script generates its own rides into eight shard files under
`output/shards/`, and also writes `output/manifest.json`,
`output/quarantine.json`, a few checkpoints under `output/checkpoints/`
and `output/training.png`. Everything is seeded, so your numbers should
match these; timings will differ.

The model is a small neural network (18 inputs, 32 tanh units, one
output), written out in numpy so that nothing is hidden: forward pass,
log loss, backward pass and momentum SGD fit in about thirty lines.
Every idea here carries over to PyTorch unchanged, and where PyTorch
has a ready-made piece (`torch.save` of a `state_dict`, a `DataLoader`
seed) the README says so.

## 1. Shard the data

```
  shards (one per week)                                  -> 8 x 50,000 rows
  size of one shard on disk                              -> 8.1 MB
  features per ride                                      -> 18
  validation share (crc32 of ride id, 1 in 10)           -> 10.0%
  manifest fingerprint                                   -> 2ee823a1152c
```

A **shard** is just one piece of the dataset in its own file. Here
it's one per week of rides: hour of day, weekend or not, rain,
temperature, member or casual rider, and which of the twelve docks the
ride started from. Shards are how big training data is stored almost
everywhere (TFRecord, WebDataset tar files, Parquet parts), for the
same reasons lesson 045 split its partitions: one shard fits in memory,
shards can be checked, shuffled and read in parallel, and a bad one can
be set aside without touching the rest.

Two decisions are made here, once, and written down:

- **The validation split is decided by the ride id**, using the stable
  hash from lesson 045: a ride is in validation if `crc32(id) % 10 == 0`.
  So the split is the same on every run and every machine, and it
  doesn't depend on which shard a ride is in or what order the shards
  are read. Split by "the first 10% of whatever I loaded" and a change in
  loading order quietly moves rides between training and validation.
- **A manifest** lists every shard with its row count and a hash of its
  contents, and the manifest itself gets a short fingerprint. Every
  checkpoint will carry that fingerprint, so a run can't be resumed on
  different data by accident.

(The hash is of the arrays, not the file. A `.npz` is a zip file, and
zip files record the time they were written, so the same data saved
twice has different bytes. Hash the thing you care about.)

## 2. Check every shard before training

One pass over the shards, one in memory at a time, before any
training:

```
    shard           rows  long rides  mean temp  non-finite
    week-01.npz   50,000       21.5%      22.79           0
    week-02.npz   50,000       21.5%      22.82           0
    week-03.npz   50,000       21.1%      22.78           0
    week-04.npz   50,000       21.3%      22.83           0
    week-05.npz   50,000       21.4%      22.84           0
    week-06.npz   50,000       21.3%      22.73       1,130
    week-07.npz   50,000       21.4%      22.81           0
    week-08.npz   50,000       21.3%      22.81           0
  temperature mean and std, merged from sums             -> 22.803  3.494
  rows quarantined (ids in output/quarantine.json)       -> 1,130 in week-06.npz
```

Week 6 has 1,130 rides with no temperature: the weather feed went down
on Saturday afternoon and wrote NaN. Everything else looks alike, which
is what you want to see. A shard whose label rate or means are way off
from its neighbours is worth a look before training, not after.

The same pass computes the temperature's mean and standard deviation
for normalisation, from **sums** that merge across shards (lesson 045,
section 3), using only training rows, so nothing about validation leaks
into the model through its inputs.

Why bother? Here's what happens if we skip the check and train on week
6 as it is:

```
  without the check: first NaN loss, week-06 batch       -> 0 (16 bad rows of 256)
  weights that are NaN one step later                    -> 100%
```

The very first batch contains 16 bad rows. The loss is NaN, the
gradients are NaN, and after one update **every** weight is NaN,
because a NaN in one input reaches every parameter through the backward
pass. Nothing crashes. The run keeps going, printing `nan`, for as long
as you let it.

So the bad rows are **quarantined**: their ids go to
`output/quarantine.json` and training skips them. Not dropped silently
(lesson 046's rule): written down, counted, and easy to go back to when
the weather feed is fixed. The training loop also has a guard of its
own: if a loss is ever not finite, it stops at once and says which
shard and batch did it. Cheap checks up front, a loud alarm inside.

## 3. Train in stages

The tempting move is to start the full run and see what happens. Every
experienced practitioner has learned not to, the hard way. Each stage
below costs seconds and answers a question that, unanswered, would
waste the whole run.

First, two reference points on the validation set (39,764 rides):

```
  validation log loss: predict the base rate             -> 0.5128
  validation log loss: the true probabilities            -> 0.4498 (the floor)
```

Predicting 20.9% for every ride is the number to beat. The floor is
the log loss of the **true** probabilities, which we only know because
we simulated the data. No model can beat it on average; the rest is
noise in the labels. Real projects don't have a floor, but they often
have a proxy (how well two humans agree, or the best published
result).

**a) Check the gradients.** Nudge a parameter up and down by 1e-6,
see how the loss changes, and compare with the gradient the backward
pass computed:

```
  a) gradient check, worst relative error                -> 1.7e-08
```

Anything around 1e-7 or below means the backward pass is right. With
PyTorch's autograd you rarely need this, but the first time you write
a custom loss or layer, you do (`torch.autograd.gradcheck`).

**b) Overfit one batch.** Take 64 rides and train on them alone:

```
  b) overfit 64 rows: loss at step 0 -> 1,500            -> 0.654 -> 0.001 (100% right)
```

A network with 641 parameters should memorise 64 examples completely.
If it can't, something is broken (the labels don't line up with the
inputs, the learning rate is wrong, a sign is flipped), and no amount
of data will fix it. It's a step in Andrej Karpathy's well-known
"recipe for training neural networks", and it takes a second.

**c) One shard, then d) everything.** Now the real loop: shards in a
shuffled order, one in memory at a time, each one's rows shuffled,
batches of 256, two epochs.

```
  c) one shard, one epoch: validation log loss           -> 0.4594 (176 steps)
  d) all 8 shards, after epoch 1: validation log loss    -> 0.4560
  d) all 8 shards, after epoch 2: validation log loss    -> 0.4516
     steps in the full run                               -> 2,810 (0.7 s)
     share of the gap from base rate to floor closed     -> 97%
```

One shard already gets most of the way, which tells you the pipeline
works and roughly what to expect. All eight shards for two epochs close
97% of the gap between the base rate and the floor. If stage c had been
no better than the base rate, you'd have stopped there and saved the
full run's time.

One detail in this loop matters for the next section. All its
randomness, the order of the shards and the order of the rows in each,
comes from generators seeded with `(seed, epoch)` and `(seed, epoch,
shard)`, created fresh each time, rather than from one generator that
keeps drawing. So the shuffle at any point in training depends only on
**where you are**, not on everything that came before.

## 4. Checkpoints

A checkpoint is everything a run needs to continue as if it had never
stopped. For this run that's:

- the **weights**;
- the **optimiser state**: here the momentum for every weight (Adam
  keeps two such arrays per weight, plus a step count);
- the **position**: epoch, which shard in that epoch's order, which
  batch in that shard, and the global step;
- the **seed**, and the **manifest fingerprint** of the data it was
  trained on.

Learning-rate schedules, gradient scalers and anything else that
changes during training belong on that list too. In PyTorch, it's the
`state_dict()` of the model, the optimiser and the scheduler, plus your
position and RNG states, all in one `torch.save`.

The script saves every 500 steps, and saves **atomically**: it writes
to a temporary file and then renames it over the real name with
`os.replace`. A rename is all-or-nothing, so a crash in the middle of a
save leaves the previous checkpoint intact instead of half a file. It
keeps only the last three.

Then it runs the training again and crashes it on purpose at step
2,345:

```
  crashed at step                                        -> 2,345
  checkpoints on disk (keep the last three)              -> step-001000.npz, step-001500.npz, step-002000.npz
  size of one checkpoint                                 -> 12.8 kB
  mean time to write one                                 -> 1.1 ms
```

Resume from step 2,000, train to the end, and compare with the run
that never crashed. Then try three resumes that each forget something:

```
    resume that restores                       max |weight diff|  val log loss
    (no crash: the reference run)                        0.0e+00        0.4516
    everything                                           0.0e+00        0.4516
    weights and position, not momentum                   3.6e-03        0.4516
    weights and momentum, a fresh shuffle                6.2e-02        0.4520
    weights only, restart the epoch list                 3.4e-01        0.4508
  steps redone after the crash                           -> 345 (of 2,345)
  steps redone with no checkpoints at all                -> 2,345
```

Restore everything and the final weights are **identical** to the run
that never crashed: not close, identical, to the last bit. That's the
standard to aim for, because it means a crash is invisible. Any result
you get can be reproduced, and any difference between two runs is
something you changed, not something that happened to you.

The other three rows are the resumes people actually write:

- **Forget the momentum** and the first few updates after resuming go
  in a different direction. Small here; with Adam, whose early steps
  are scaled by its running averages, a reset often shows up as a loss
  spike just after every resume.
- **Forget how the data was being shuffled** (say the generator was
  seeded from the clock) and the rest of the run sees the data in a
  different order. The model ends up about as good, but it's a
  different model.
- **Keep only the weights** and start "epoch 1" again, and the model
  sees the first 2,000 steps' data twice. Its validation loss is
  slightly *lower* here, and that's the trap: it trained for 2,000
  more steps than the run it's being compared with, so the comparison
  is meaningless, and you'd never know from the number.

None of the three is a disaster on a small model. All of them make it
impossible to say whether a change you made helped, because the
baseline run can't be reproduced.

How often to checkpoint is a trade between the cost of saving and the
work you'll lose:

```
    checkpoint every   checkpoints written   disk written   worst-case steps redone
                 50                    56          0.7 MB                        49
                500                     5          0.1 MB                       499
              5,000                     0          0.0 MB                     2,809
```

Here a checkpoint costs a millisecond, so every 50 steps would be fine.
For a big model a checkpoint can be gigabytes and take minutes, and the
usual rule of thumb is to save often enough that a crash costs you no
more than you're willing to redo, say 15 to 30 minutes of training.
Checkpoint less often than your run is long and you have no checkpoints
at all, which is the last row.

## 5. Replay

Checkpoints aren't just for crashes. They're also how you debug a run
that didn't crash but did something odd. Say the biggest batch loss in
the second epoch makes you curious:

```
  biggest batch loss in epoch 2                          -> step 2,755: 0.575812
  replayed from checkpoint                               -> step 2,500: 0.575812 (same: True)
  replay took                                            -> 255 steps, 0.08 s (from step 0: 2,755 steps, 0.72 s)
  where that batch came from                             -> week-03.npz, batch 120, ride ids 100,362-149,588
  long rides in that batch vs its shard                  -> 28.5% vs 21.2%
```

Load the checkpoint before it, run 255 steps, and the same loss comes
back, bit for bit. Because the shuffle depends only on position, the
replay knows exactly which shard and batch step 2,755 used, and we can
look inside: 28.5% long rides against 21.2% in its shard. About three
standard deviations for a batch of 256, which is about what the most
extreme of 1,400 batches should look like. Nothing's broken; one
unlucky batch.
Finding that out cost a tenth of a second instead of a full rerun.

On a run that takes days, the gap is the whole point. "Replay from the
checkpoint before the spike, with extra logging switched on" is how
large-scale training runs are actually debugged, and it only works if
resuming is exact.

Open `output/training.png`: the loss falls fast in the first couple of
hundred steps and then creeps toward the floor; the crash, the resume
point and the replayed step are marked.

## What to remember

- Store big training data as **shards** with a **manifest**: rows and a
  content hash per shard, and a fingerprint that every checkpoint
  carries.
- Split train and validation with a **stable hash of an id**, never by
  position in whatever you happened to load.
- **Check every shard before training**, and quarantine bad rows with a
  record. One NaN poisons every weight in one step. Keep a guard in the
  loop that stops loudly and says where.
- **Train in stages**: gradient check, overfit one batch, one shard, then
  everything. Each costs seconds and can save the whole run.
- A **checkpoint** is everything needed to continue: weights, optimiser
  state, schedule, position in the data, seeds. Write it atomically and
  keep a few.
- Derive randomness from **position** (seed, epoch, shard) and resuming
  is exact. Exact resumes make crashes invisible and make replays
  possible.

## What to do now

1. Run `lesson.py`, open `output/training.png`, `output/manifest.json`
   and `output/quarantine.json`, and find each number from this page.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 048, **Capstone, part 1: choose and scope**. You've now
   got the whole toolkit. Time to pick a project and use it.
