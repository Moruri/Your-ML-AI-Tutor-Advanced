# Lesson 045 - Exercises

Two quick checks, a diagnosis, two hands-on experiments, and an optional
puzzle. Predict first, then run.

Activate your venv. For the hands-on tasks, copy the lesson's `lesson.py`
somewhere of your own and edit the copy. From the repo root:

```bash
mkdir -p my_work_045
cp lessons/phase-5-large-scale-data-and-capstone/lesson-045-data-that-doesnt-fit-in-memory/lesson.py my_work_045/
cd my_work_045
python lesson.py
```

A full run takes about ten seconds and regenerates `output/rides.csv`
next to the script. The useful pieces: `rows(path)` is the streaming
generator (each row is a list of six strings), `chunks(path, chunksize)`
reads the file in typed pandas chunks, `partition_of(key, p)` is the
stable hash, `spill(path, p)` and `finish(p)` are the two stages of the
external group-by, and `P`, `CHUNK` and `BUDGET_MB` are the settings.

---

## 1. Merge it by hand

a) Chunk A has 100 rides with a mean of 10 minutes. Chunk B has 300
   rides with a mean of 20 minutes. What's the true mean, and what does
   the mean of the two chunk means say?
b) Chunk A's minutes are [4, 6, 8] and chunk B's are [10, 30]. Give the
   true median and the median of the chunk medians.
c) For each, say whether you can get the exact answer for the whole
   file by keeping a small, fixed amount of state per chunk: the
   maximum ride; the number of rides over 60 minutes; the 90th
   percentile of `fare_kes`; the number of distinct stations; the
   number of distinct riders.

<details>
<summary>Check yourself</summary>

a) True mean: (100 x 10 + 300 x 20) / 400 = **17.5**. Mean of means:
(10 + 20) / 2 = **15**. The mean of means gives A as much weight as B,
though B has three times the rides. Carry (sum, count) = (1000, 100)
and (6000, 300), add them, divide once.

b) All five values: [4, 6, 8, 10, 30], median **8**. Chunk medians are
6 and 20, and their median (with two values, their average) is **13**.
There's no small summary of a chunk that fixes this in general.

c) **Maximum:** yes, keep the running max. **Rides over 60:** yes, a
count. **90th percentile of `fare_kes`:** yes, but only because fares
are whole shillings in a known range (50 plus 5 per started minute,
below 180 minutes), so a counter per possible fare holds the whole
distribution, like the 1,800 counters in section 3. **Distinct
stations:** yes in practice, there are twelve, so a set of twelve.
**Distinct riders:** no; the set grows with the number of riders. You
need section 4's partitions, or an approximation (see the puzzle).

</details>

---

## 2. Diagnose it

Each of these happened to someone processing a big file in pieces. Say
which idea from this lesson explains it.

a) A nightly job reports total revenue. The total differs by a few
   shillings depending on which server ran it, and the servers use
   different chunk sizes.
b) A job that partitions users into 100 files is killed halfway and
   restarted. Afterwards, some users appear twice in the final report,
   with different totals.
c) Somebody computes the average session length per country by
   averaging the daily averages for the year. Their number for a
   country with a big summer festival is far below the analytics
   vendor's.
d) A per-user group-by spills into 50 partitions on a cluster. 49
   workers finish in a minute; one runs for an hour and then runs out
   of memory.

<details>
<summary>Check yourself</summary>

a) **Float summation** that depends on grouping (section 5a). Store
money as integers and sum integers; then any chunk size, any order and
any server give the same total.

b) An **unstable hash** (section 5b). If the partition was chosen with
Python's `hash()`, the restarted process used a different salt, so the
same user went to a different file the second time. A stable hash puts
each user in the same file on every run, so a restart can safely
redo a partition.

c) **Mean of means** (section 3). Festival days have many more
sessions, and possibly different lengths; averaging daily averages
gives a quiet Tuesday the same vote as the busiest day of the year.
Carry total length and total sessions per country.

d) A **hot key** (section 4). Hashing spreads keys evenly, not rows, so
one partition got a few enormous users (or a "user" that's really a
bot, or a default ID like 0 or "unknown"). The puzzle below is about
what to do.

</details>

---

## 3. Hands-on: how many partitions?

Change `P = 16` to `P = 4`, run, then `P = 64`. Before you do, predict
three things: the peak while spilling, the peak while finishing, and
the largest partition. (The partition files are named `part-00.csv` to
`part-15.csv`; for 64 they still fit two digits.)

<details>
<summary>What you should see</summary>

```
P = 4    spill peak 0.22 MB   finish peak 6.70 MB   largest partition 89,233 rows
P = 16   spill peak 0.63 MB   finish peak 2.42 MB   largest partition 30,035 rows
P = 64   spill peak 2.19 MB   finish peak 1.08 MB   largest partition 13,023 rows
```

The answers (distinct riders, the top 5) are identical every time;
that's the whole point of partitioning by key.

The **finish** peak falls as P grows, roughly with the largest
partition: with 4 partitions each holds a quarter of the data, which
is over budget.

The **spill** peak *rises* with P. Every open file has a write buffer
in memory, so 64 open files cost more than 4. On a real system there's
also a limit on open files (often 1,024 per process), and thousands of
tiny files are slow to create and read back. Too few partitions and
one doesn't fit; too many and the spilling becomes the cost.

And the largest partition never gets near an even split: at P = 64 an
even split is 4,688 rows, and the biggest has 13,023, because rider
R010010's 8,032 rides all land in it. More partitions can't split one
key.

</details>

---

## 4. Hands-on: a variance that merges

Section 3's table says variance merges exactly from a small state. Add
a pass over `chunks(LOG)` that computes the variance of `minutes` for
the whole file without ever holding more than one chunk, and compare it
with the variance from the full DataFrame, `152.6959` (population
variance, `ddof=0`).

Hint: for each chunk keep its count n_b, mean m_b and M2_b, the sum of
squared deviations from its own mean. Two pieces (n_a, m_a, M2_a) and
(n_b, m_b, M2_b) merge into n = n_a + n_b, d = m_b - m_a, mean = m_a +
d n_b / n, and M2 = M2_a + M2_b + d^2 n_a n_b / n. The variance is
M2 / n.

<details>
<summary>One solution</summary>

```python
n, mean, m2 = 0, 0.0, 0.0
for c in chunks(LOG):
    x = c["minutes"].to_numpy().astype(np.float64)
    nb, mb_ = len(x), x.mean()
    m2b = ((x - mb_) ** 2).sum()
    d, tot = mb_ - mean, n + nb
    mean += d * nb / tot
    m2 += m2b + d * d * n * nb / tot
    n = tot
print(m2 / n, np.sqrt(m2 / n))
```

```
152.6959...  12.357...
```

It matches to the digits that matter. (The `float32` read costs a
little in the far decimals, as section 5a showed.) This is Chan's
parallel algorithm, and it's how databases and Spark merge variances
across workers. The tempting alternative, summing x and x squared and
using E[x^2] - E[x]^2 at the end, also merges, but it subtracts two
large, nearly equal numbers and loses precision badly when the mean is
large compared with the spread. Try it on `minutes + 1e6` and compare.

</details>

---

## 5. Optional puzzle: the hot key

Suppose one key holds 40% of all rows: say, every ride with a broken
app has `rider_id = "R000000"`. With partitioning by rider, one
partition holds at least 40% of the file, whatever P is. What can you
do? Think of at least two answers, and say what each one costs.

<details>
<summary>Some answers</summary>

- **Look at it first.** A key with 40% of the rows is very often a
  data problem: a default value, a test account, a bot. The right move
  may be to fix or drop it upstream, and report how many rows it was.
- **Handle the hot keys separately.** Count keys in a first pass (or
  from a sample, section 5c), pull out the few heavy ones, and stream
  them: per-rider *totals* for one rider are a single number, so they
  need no memory at all. Partition only the rest.
- **Salt the key.** Send the hot key's rows to `(key, i)` for i in
  0..S-1, chosen by row, so they spread over S partitions. Each
  partition computes a partial total for its salted piece, and a small
  second step adds the S partials up. This works for anything that
  merges (sums, counts, max), and it's how Spark and others handle
  skew. It doesn't work directly for a per-key median.
- **Two-level aggregation.** Pre-aggregate inside each chunk before
  spilling (one row per rider per chunk instead of one per ride). Hot
  keys shrink the most, because they have the most rows to collapse.

The general lesson: the biggest partition decides whether the job
fits, and it's decided by your data, not by P.

</details>
