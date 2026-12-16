# Lesson 047 - Exercises

Two quick checks, two hands-on experiments, and an optional puzzle.
Predict first, then run.

Activate your venv. For the hands-on tasks, copy the lesson's `lesson.py`
somewhere of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_047
cp lessons/phase-5-large-scale-data-and-capstone/lesson-047-training-at-a-scale-you-can-still-debug/lesson.py my_work_047/
cd my_work_047
python lesson.py
```

A full run takes a few seconds. The useful pieces: `SHARDS` is the list
of shard files, `load_shard(path, split)` returns `(X, y, ride_id)` for
one shard, `train(shards, epochs, state=None, ckpt_every=None,
crash_at=None, stop_at=None, shuffle_seed=SEED)` runs the loop and
returns `(state, log)`, and `save_checkpoint` / `load_checkpoint` do
what they say. `val_loss(p)` scores a set of weights.

---

## 1. What goes in the checkpoint?

A colleague's training script saves these every 1,000 steps. For each
one, say whether an exact resume needs it, and why.

a) The model's weights.
b) The list of every batch loss so far.
c) The Adam optimiser's two moment arrays and its step count.
d) The learning rate scheduler's state (it warms up, then decays).
e) The validation set.
f) The epoch number and the index of the next batch.
g) The state of the random generator used for dropout.
h) The git commit of the training code.

<details>
<summary>Check yourself</summary>

**Needed for an exact resume:** a, c, d, f, g. Without c, Adam's next
steps are scaled by fresh, empty averages and usually jump. Without d,
the schedule restarts its warm-up from scratch, and the learning rate
is suddenly wrong. Without f, you either repeat data or skip it.
Without g, dropout masks differ from the original run, so the weights
diverge, slowly but for good.

**Not needed:** b and e. The loss history is nice to keep (append it
to a log file as you go, so a crash doesn't lose it), but training
doesn't read it. The validation set is data; it belongs in the
manifest, not in every checkpoint.

**h is the interesting one.** Training doesn't read it, but if the
code changed between the crash and the resume, "exact" is off the table
whatever else you saved. Store it (and the manifest fingerprint) in
the checkpoint, and warn loudly on a mismatch, the way
`load_checkpoint` refuses a checkpoint trained on different data.

</details>

---

## 2. Read the table

In section 4, the resume that kept only the weights and restarted the
epoch list ended with a validation loss of 0.4508, lower than the
reference run's 0.4516.

a) Is it a better way to resume? What would you need to check before
   believing it's better at all?
b) The gap is 0.0008. Without running anything, is that likely to be
   a real difference or noise?

<details>
<summary>Check yourself</summary>

a) No. It trained for 2,000 more steps than the reference and saw the
first 2,000 steps' worth of data twice, so it's not the same
experiment. The fair comparison is the reference run trained for the
same total number of steps. More generally, a resume that changes the
result is a bug even when the result happens to look good, because next
time it'll go the other way and you won't know which runs to trust.

b) Probably noise. The "fresh shuffle" row, which differs from the
reference only in the order of the data, moved the loss by 0.0004.
Changes of that size come from the shuffle alone. To claim a
difference of 0.0008, you'd want several seeds of each and a gap
clearly bigger than the spread between seeds (lessons 007 and 043 on
honest comparisons).

</details>

---

## 3. Hands-on: a checkpoint written in half

Crashes don't wait for a save to finish. Simulate one: after the
crash-and-resume block in section 4 (just before the line
`print("\n    checkpoint every ...`), add

```python
latest = sorted(CKPT_DIR.glob("step-*.npz"))[-1]
data = latest.read_bytes()
latest.write_bytes(data[: len(data) // 2])  # the machine died mid-write
load_checkpoint(latest)
```

Predict what happens. Then make the resume robust: write a function
`load_latest_good()` that tries the checkpoints newest first and
returns the first one that loads, and use it instead.

<details>
<summary>What you should see</summary>

```
zipfile.BadZipFile: File is not a zip file
```

Half a checkpoint is no checkpoint. A resume script that always loads
"the newest file" now fails on every restart, which is worse than no
checkpoint at all, because it blocks the restart until a human deletes
the file.

```python
def load_latest_good():
    for path in sorted(CKPT_DIR.glob("step-*.npz"), reverse=True):
        try:
            return load_checkpoint(path)
        except Exception as e:  # BadZipFile, KeyError, ValueError...
            print(f"  skipping {path.name}: {e}")
    return None  # nothing usable: start from scratch
```

With it, the resume falls back one checkpoint and costs 500 more steps.
That's why the lesson keeps the last three rather than just one.

The lesson's `save_checkpoint` already avoids this in the common case,
by writing to a `.tmp` file and renaming it into place with
`os.replace`: the real name only ever points at a complete file. Keep
both defences. The rename handles crashes during a save; the fallback
handles everything else (a full disk, a bad copy from cloud storage, a
file that was fine when written and isn't now).

</details>

---

## 4. Hands-on: one generator to shuffle them all

The lesson derives every shuffle from `(seed, epoch, shard)`. The more
common way is one generator, created once, that keeps drawing. In
`train`, just after `p, vel = state["p"], state["vel"]`, add

```python
    gen = np.random.default_rng(shuffle_seed)
```

and change the row shuffle to

```python
            perm = gen.permutation(len(y))
```

Predict the "everything" row of section 4's table. Then fix it without
going back to derived seeds.

<details>
<summary>What you should see</summary>

```
    resume that restores                       max |weight diff|  val log loss
    (no crash: the reference run)                        0.0e+00        0.4528
    everything                                           4.3e-02        0.4531
```

(The reference itself changes, because the shuffles are different
draws now.) "Everything" isn't everything any more: the resumed run
creates a fresh generator, which starts drawing from the beginning, so
from the resume onwards every shard gets a different shuffle from the
one the original run would have used.

The fix is to treat the generator as part of the state. Save
`gen.bit_generator.state` (a small dict) in the checkpoint, and on
resume create the generator and set `gen.bit_generator.state` back.
There's a subtlety: the checkpoint is saved in the middle of a shard,
after that shard's permutation was drawn, so you also need to save that
permutation (or the generator state from *before* it was drawn) to
finish the shard the same way. Get that right and the row goes back to
0.0e+00.

It works, but it's fiddly, and every new source of randomness
(dropout, augmentation, a sampler) needs the same care. Deriving seeds
from position makes all of that unnecessary, which is why large
training frameworks increasingly do it. In PyTorch, the equivalents are
saving `torch.get_rng_state()` (and the CUDA one) in the checkpoint, and
seeding each epoch's `DataLoader` shuffle with `sampler.set_epoch(epoch)`
or a generator seeded from the epoch.

</details>

---

## 5. Optional puzzle: four workers

The run moves to four machines. Each takes a quarter of every batch,
computes gradients, and the four gradients are averaged before each
update (data parallelism). Machine 3 crashes at step 10,400; the
newest checkpoint is from step 10,000.

a) What does each machine need to know to resume on exactly the right
   rows?
b) Must all four save a checkpoint, or only one?
c) The restart only gets three machines. Can the run continue, and can
   it still be exact?

<details>
<summary>One answer</summary>

a) The same position everyone needs (epoch, shard order, batch index,
step), plus its own **rank** (0 to 3) and the **world size** (4).
Each machine takes rows `rank, rank + 4, rank + 8, ...` of every
batch, all of which follow from the shared, position-derived shuffle.
No machine has to remember anything the others don't.

b) The weights and optimiser state are identical on all four after
every averaged update, so one copy is enough: usually rank 0 saves,
and everyone waits at a barrier until the save is done. (Very large
models are split across machines, and then each saves its own piece,
plus one small file that says which pieces go together.)

c) It can continue: resume from step 10,000 with a world size of 3 and
each machine taking a third of each batch. Whether it's exact depends
on whether the **global** batch is unchanged. Keep it at 256 (so each
machine takes 85 or 86 rows) and every update averages the same rows
as before, so the result matches to within floating-point rounding
(sums in a different order round differently, so not always to the
last bit). Let each machine keep 64 rows and the global batch drops to
192, the training dynamics change, and the learning rate probably
needs adjusting. This is what "elastic" training systems such as
`torchrun --nnodes=1:4` handle for you, and it's why they insist the
global batch size is a setting, not an accident of how many machines
showed up.

</details>
