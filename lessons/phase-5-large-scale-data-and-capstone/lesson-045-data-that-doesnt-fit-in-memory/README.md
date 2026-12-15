# Lesson 045 - Data that doesn't fit in memory

**Phase 5 - Large-scale data and the advanced capstone** | Week 5, Day 1 | Tuesday 2026-12-15

> **Goal:** Process a file larger than RAM with chunking or generators,
> and keep the result reproducible.

Time: about 75 minutes to read and run, plus the exercises. Needs only
the standard library, `numpy`, `pandas` and `matplotlib`, downloads
nothing, and the script runs in about ten seconds on a laptop CPU.

---

Welcome to phase 5, the last one. Every lesson so far started with a
line like `df = pd.read_csv(...)` and never thought about it again. That
line quietly assumes the whole dataset fits in memory, with room to
spare for the copies pandas makes along the way. For a month of rides at
a small bike share, it does. For a year of rides at a big one, or a
week of app clicks, or a sensor that reports every second, it often
doesn't: the file is 200 GB and the laptop has 16.

The good news is that most questions don't need the whole file at once.
A total needs a running total. A count per station needs twelve
counters. The skill is knowing **how much state** a question really
needs, keeping only that, and making sure that the answer you get in
pieces is exactly the answer you'd have got in one go. Today we take a
ride log from Mji Bikes (the made-up bike share from lessons 042 to
044), give ourselves a tiny pretend memory budget, and answer the same
questions four different ways.

## How to follow along

Venv active, `python` in the repo root:

```bash
python lessons/phase-5-large-scale-data-and-capstone/lesson-045-data-that-doesnt-fit-in-memory/lesson.py
```

The script **generates** its own ride log (300,000 rows, about 16 MB)
into `output/rides.csv`, so there's nothing to download. It also writes
temporary partition files (deleted at the end), `output/manifest.json`
and `output/memory.png`. Everything is seeded, so your numbers should
match these; timings will differ.

The file is small enough to run in seconds, so we **pretend** the memory
budget is 3 MB. That's silly in absolute terms and honest in relative
ones: every ratio below (file to DataFrame, chunk to whole, one
partition to all of them) is the same at 200 GB.

Peaks are measured with `tracemalloc`, from the standard library. It
counts memory allocated by Python objects and numpy arrays, which is
most of what matters here. It also slows Python-heavy code down
several-fold while it's on, so read the timings as relative.

## 1. A file that's "too big"

```
  rows written                                           -> 300,000
  file size on disk                                      -> 15.9 MB
  pretend memory budget                                  -> 3.0 MB
  first rows:
    ride_id,start_time,station,rider_id,minutes,fare_kes
    0,2026-11-01 00:00:15,Uhuru Park,R019361,91.4,510
    1,2026-11-01 00:00:18,Uhuru Park,R013274,35.2,230
  pd.read_csv(whole file): peak while loading            -> 59.1 MB  (0.46s)
  the DataFrame afterwards (deep)                        -> 61.9 MB = 3.9x the file
    column 'ride_id' (int64)                             -> 2.4 MB
    column 'start_time' (object)                         -> 20.4 MB
    column 'station' (object)                            -> 17.5 MB
    column 'rider_id' (object)                           -> 16.8 MB
    column 'minutes' (float64)                           -> 2.4 MB
    column 'fare_kes' (int64)                            -> 2.4 MB
```

Thirty days of rides, one row each, in time order, the way a real log
arrives. The generator writes it in blocks of 50,000 rows, so even
*making* the file never holds all of it. It also builds in the kind of
drift real data has, which will matter in section 3: a station (Museum
Hill) that opens halfway through the month, longer rides at weekends,
Uhuru Park busy at weekends and quiet in the week, and shorter rides
once the rains start on day 20.

The first surprise is the size. A 16 MB file becomes a **62 MB**
DataFrame, nearly four times bigger. The numbers are fine: an `int64`
is 8 bytes, so 300,000 of them is 2.4 MB. The strings are the problem.
Each `object` cell is an 8-byte pointer to a full Python string, and
every string carries 40 to 50 bytes of overhead (depending on your
Python version) before its first character. "R019361" is 7 characters
on disk and 56 bytes per cell in memory. Three string columns
are 88% of the frame.

So the first rule of big data on a small machine: the file size is not
the memory size. A CSV can easily take 3 to 10 times its size once
loaded, and the copies made during a `groupby` or a `merge` can double
that again. If the file is a third of your RAM, it probably doesn't
fit.

While the frame is in memory, the script computes every answer the
easy way and keeps it, so each method below can be checked against it.
After that, the frame is deleted and we never load the whole file
again.

## 2. Stream it

```python
def rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # the header
        yield from reader
```

That's a **generator**: calling `rows(path)` doesn't read anything. Each
time the loop asks for the next row, it reads one line, hands it over,
and forgets it. The loop that uses it keeps one count and one running
total per station:

```
  peak memory                                            -> 0.04 MB  (1.20s)
  matches pandas on counts and means                     -> True
```

Forty kilobytes, against 59 MB. And, more importantly, the peak doesn't
depend on the length of the file at all. Thirty days or thirty years,
the state is twelve counts and twelve totals. That's the property to
look for: **memory that grows with the answer, not with the data**.

The price is speed and convenience. Pure Python, row by row, is slow
next to pandas' compiled parser, and you write every aggregation by
hand. Streaming is right for simple aggregates and for data that never
ends (which is tomorrow's lesson). For anything that looks like
analysis, we want pandas back, in pieces.

## 3. Chunks

`pd.read_csv(path, chunksize=12_500)` returns an iterator of
DataFrames, 12,500 rows at a time. Two things decide whether this
works.

**Dtypes.** We only read the columns we need, and tell pandas what
they are: `station` as a category (twelve strings stored once, plus a
small integer per row), `minutes` as `float32`, `fare_kes` as `int16`.

```
  one chunk in memory, with these dtypes (deep)          -> 0.79 MB
  one chunk, if the dtypes had been left alone           -> 2.58 MB
  peak memory over the whole pass                        -> 2.55 MB  (0.28s)
  counts match                                           -> True
```

Choosing dtypes is a third of the memory for free, and it's often the
difference between a chunk size that's comfortable and one that isn't.
(`rider_id` stays a string here; we'll deal with it in section 4.)

**How the pieces combine.** Each chunk gives a partial answer, and you
have to merge them. Some summaries merge perfectly; some don't merge at
all.

```
  mean = total sum / total count: worst error            -> 0.000000 min
  mean of chunk means: worst error                       -> 2.30 min (Uhuru Park)
  true median ride                                       -> 12.10 min
  median of chunk medians                                -> 11.90 min
  median from 1,800 counters (one per 0.1 min)           -> 12.10 min
```

![peak memory for each approach against the pretend budget, and the error from averaging chunk means per station](output/memory.png)

The tempting shortcut is to average the chunk means. It's off by **2.3
minutes** for Uhuru Park, because the file is in time order and the
chunks aren't alike. Weekend chunks hold lots of long Uhuru Park rides;
weekday chunks hold a few short ones. The mean of means gives each
chunk the same vote, so the few weekday rides count as much as the many
weekend ones. The fix is to carry **sums and counts**, which add up
exactly, and divide once at the end. Error: zero.

The median is harder, because no small summary of a chunk lets you
merge medians exactly. The median of chunk medians is close here (11.9
against 12.1), and close is all it is: on data with more drift it can
be far off, and there's no bound on how far. But look at the data: ride
times are recorded to a tenth of a minute and capped below 180. That's
only 1,800 possible values, so 1,800 counters hold the **entire
distribution** exactly, and any quantile falls out of them. Knowing
your data's resolution turned a hard problem into a trivial one. When
the values really are continuous, the same idea with fixed-width bins
gives a median that's off by at most half a bin, and you choose the bin.

A useful way to sort aggregates, then:

| Merges exactly from small state | Needs care |
|----------------|------------|
| count, sum, min, max | median and other quantiles (exact only with all values, or a known resolution) |
| mean (as sum and count) | distinct count (state grows with the number of keys) |
| variance (as count, mean, sum of squared deviations) | top-k by a total (needs every key's total first) |
| histograms with fixed bins | anything "per key" when keys keep arriving |

The right-hand column is where it gets interesting.

## 4. When the state itself grows

Now a question with a key that isn't twelve stations: **total minutes
per rider**, and who rode most. Streaming it means one dict entry per
rider, and riders keep turning up.

```
    after  30,000 rows: 13,427 riders in the dict        -> 1.41 MB
    after 120,000 rows: 28,884 riders in the dict        -> 3.07 MB
    after 210,000 rows: 34,659 riders in the dict        -> 3.49 MB
    after 270,000 rows: 36,643 riders in the dict        -> 3.63 MB
  peak memory, one dict for everyone                     -> 3.69 MB  (1.42s)
  distinct riders                                        -> 37,300
```

The state grows with the number of **distinct riders**, not with rows.
The growth levels off here only because Mji Bikes has 40,000 possible
riders, and it's already over budget. A service with ten million riders would
need hundreds of times more, and no choice of dtype fixes that.

The standard way out is to **spill to disk**. Pass over the file once,
and write each row to one of P partition files, chosen by hashing the
key: `crc32(rider_id) % P`. Every ride by the same rider lands in the
same file, always. Then process the files one at a time: each holds
roughly a P-th of the riders, so each fits, and since no rider is split
across files, the per-rider totals in each file are complete.

```
  spill into 16 partition files: peak                    -> 0.63 MB  (1.47s)
  finish one partition at a time: peak                   -> 2.42 MB  (0.16s)
  largest partition                                      -> 30,035 rows (of 300,000)
  distinct riders, summed over partitions                -> 37,300  (pandas said 37,300)
  top 5 riders by minutes match pandas                   -> True
    R010010                                              -> 123,574.2 min
    R012642                                              -> 70,388.4 min
    R005633                                              -> 49,371.3 min
```

Under budget at both stages, and exactly the answer pandas gave. The
top 5 overall is just the best of each partition's top 5, merged:
anyone in the overall top 5 must be in their own partition's top 5.

This is an **external group-by**, and it's the idea under the
shuffle in Spark, the spill in a database's hash join, and `sort |
uniq -c` on a file bigger than memory. Learn it once at this scale and
the big systems stop being mysterious.

Look at the largest partition, though: 30,035 rows, when an even split
would be 18,750. One rider, R010010, took 8,032 rides this month (a
courier, perhaps), and all of them land in the same file. Hashing
spreads **keys** evenly, not rows. A few hot keys make one partition
much bigger than the rest, and the biggest partition is the one that
has to fit. Real systems hit this all the time; exercise 5 asks what
you'd do about it.

## 5. Reproducible

An answer computed in pieces should not depend on how big the pieces
were, which machine ran it, or which day. Four habits:

**a) The same answer for any chunk size.**

```
     chunk   7,000: float32   4,594,254.00   float64  4594254.200099707   integer tenths   45,942,542
     chunk  25,000: float32   4,594,254.50   float64  4594254.200099707   integer tenths   45,942,542
     chunk 100,000: float32   4,594,254.00   float64  4594254.200099707   integer tenths   45,942,542
```

Same file, same total minutes, three chunk sizes. Summed in `float32`,
the total **changes with the chunk size**: at 4.6 million a `float32`
can only step in halves, and different groupings round differently.
In `float64` it's the same every time, but it isn't the true total,
which is exactly 4,594,254.2: we read `minutes` as `float32` in section
3, each value was rounded on the way in, and widening it afterwards
doesn't bring the lost digits back. Converted to **integer tenths of a
minute**, it's exact and identical however you chunk it. Money and
anything else you'll want to reconcile belongs in integers (cents,
shillings, tenths). `float32` was fine for a mean; it's wrong for a
total someone will check.

**b) A hash that's the same tomorrow.**

```
     PYTHONHASHSEED=1: hash() puts it in partition  3, crc32 in partition 10
     PYTHONHASHSEED=2: hash() puts it in partition  1, crc32 in partition 10
     PYTHONHASHSEED=3: hash() puts it in partition  2, crc32 in partition 10
```

Python's built-in `hash()` for strings is salted with a random seed
every time Python starts (a defence against attacks on dictionaries).
Partition by `hash()` and the final totals are still right, but the
partition files differ on every run: a job that crashes and resumes
would put the same rider in two files, and any debugging that says
"look at partition 3" points at different data each time. `zlib.crc32`
(or `hashlib`) gives the same number on every run and every machine.

**c) A sample you can get again.** Sometimes you want a sample of a big
file to explore by hand. Taking the first 1,000 rows is a sample of the
first few minutes of 1 November. **Reservoir sampling** gives a uniform
random sample in one pass, without knowing the length in advance: keep
the first k rows, then keep row i with probability k / (i + 1),
replacing a random member.

```
     same seed, same sample                              -> True
     sample mean ride vs the whole file                  -> 15.48 vs 15.31 min
```

**d) Write down what you ran.** The script streams the input through
SHA-256 (one megabyte at a time, so even this is constant memory) and
saves `output/manifest.json` with the file's size and hash, the seed,
the chunk size, the number of partitions, the hash function and the
results. When someone asks in March why the number in your report
doesn't match theirs, the manifest tells you in a minute whether it was
the data, the settings or the code.

## What to remember

- The file size is not the memory size. Strings in `object` columns
  can make a DataFrame several times bigger than its CSV.
- Ask how much **state** a question needs. Streaming with a generator
  works whenever that state is small and fixed: memory that grows with
  the answer, not the data.
- Chunks with good dtypes give you pandas back. Merge partial results
  through **sums and counts**, never means of means or medians of
  medians. Fixed bins (or your data's real resolution) make quantiles
  mergeable.
- When the state grows with the keys, **spill to disk**: hash each key
  into a partition file, then finish one partition at a time. Hashing
  balances keys, not rows; hot keys make one partition big.
- Reproducible means: the same answer for any chunk size (integers for
  totals), a stable hash, a seeded sample, and a manifest of exactly
  what ran.

## What to do now

1. Run `lesson.py`, open `output/memory.png` and `output/manifest.json`,
   and find each number from this page in them.
2. Do the exercises in [`exercises.md`](exercises.md).
3. Next: lesson 046, **Streaming, windows and late events**. Today the
   file had an end. Tomorrow the data never stops arriving, and some of
   it turns up late.
