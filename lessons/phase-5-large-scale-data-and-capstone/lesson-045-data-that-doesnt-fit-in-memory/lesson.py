"""
Lesson 045 - Data that doesn't fit in memory

Every lesson so far loaded its data in one line and never thought about it
again. Real logs don't cooperate: a year of rides, clicks or sensor readings is
often bigger than the machine you're on. Today we take a ride log from the
made-up Mji Bikes service (the bike share from lessons 042-044), pretend our
memory budget is tiny, and answer the same questions without ever holding the
whole file:

  1. Make a file that's "too big", and see what loading it naively costs.
  2. Stream it: a generator that reads one row at a time, in constant memory.
  3. Chunks: pandas in pieces, with dtypes that fit, and the aggregates that
     combine across chunks (sums and counts) and the ones that don't (means
     of means, medians of medians).
  4. When the state itself grows: one entry per rider. Spill to disk by
     hashing each rider into a partition file, then finish one partition at
     a time.
  5. Reproducible: the same answer for any chunk size, a stable hash, a
     seeded one-pass sample, and a manifest that says exactly what was run.

The file is a few tens of megabytes so this runs in seconds; the memory budget
is pretend, but the ratios are real and they scale.

Run it with (inside your venv):

    python lesson.py

Read it alongside README.md in this folder. Each numbered section here matches
a numbered section there. It writes the generated log, partition files,
`output/manifest.json` and `output/memory.png` into `output/` (ignored by
git). It needs only the standard library, numpy, pandas and matplotlib,
downloads nothing, and runs in about ten seconds on a laptop CPU.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import tracemalloc
import zlib
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
LOG = OUT / "rides.csv"
SEED = 45
N_ROWS = 300_000
BUDGET_MB = 3.0  # the pretend memory budget


def show(label, value):
    print(f"  {label:<54} -> {value}")


def mb(n_bytes):
    return n_bytes / 1e6


def peak_of(fn, *args, **kwargs):
    """Run fn and return (result, peak traced memory in MB, seconds)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    seconds = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, mb(peak), seconds


# ---------------------------------------------------------------------------
# 1. A file that's "too big"
# Thirty days of rides, written in blocks so that even *making* the file never
# holds it all. The file is in time order, like a real log, and the data has
# the kind of drift real data has: a station that opens halfway through the
# month, longer rides at weekends, and shorter rides once the rains start.
# ---------------------------------------------------------------------------
STATIONS = ["Kenyatta Ave", "Moi Ave", "Uhuru Park", "Railways", "Westlands", "Kilimani",
            "Ngara", "Upper Hill", "Parklands", "Hurlingham", "Yaya Centre", "Museum Hill"]
NEW_STATION = "Museum Hill"  # opens on day 15
N_RIDERS = 40_000
T0 = np.datetime64("2026-11-01T00:00:00")


def write_log(path, n_rows, seed, block=50_000):
    rng = np.random.default_rng(seed)
    popularity = np.array([12, 10, 6, 9, 11, 7, 5, 6, 5, 4, 5, 8], float)
    rider_weight = 1 / np.arange(1, N_RIDERS + 1) ** 0.8  # a few riders ride a lot
    rider_weight /= rider_weight.sum()
    rider_ids = rng.permutation(N_RIDERS)  # so rider 0 isn't always the keenest
    seconds = np.sort(rng.integers(0, 30 * 86400, n_rows))
    with open(path, "w", newline="") as f:
        f.write("ride_id,start_time,station,rider_id,minutes,fare_kes\n")
        for lo in range(0, n_rows, block):
            s = seconds[lo:lo + block]
            day = s // 86400
            p = np.tile(popularity, (len(s), 1))
            p[day < 15, STATIONS.index(NEW_STATION)] = 0
            weekend = np.isin((day + 6) % 7, [5, 6])  # 1 Nov 2026 is a Sunday
            p[:, STATIONS.index("Uhuru Park")] *= np.where(weekend, 4.0, 0.5)  # the park is a weekend place
            p /= p.sum(1, keepdims=True)
            st = (p.cumsum(1) > rng.random((len(s), 1))).argmax(1)
            mean_min = 14 + 8 * weekend - 5 * (day >= 20) + 6 * (st == STATIONS.index("Uhuru Park"))
            minutes = np.round(np.clip(rng.gamma(2.0, mean_min / 2.0), 1, 179.9), 1)
            fare = 50 + 5 * np.ceil(minutes).astype(int)  # lesson 042's pay-as-you-go prices
            riders = rider_ids[rng.choice(N_RIDERS, len(s), p=rider_weight)]
            stamps = (T0 + s.astype("timedelta64[s]")).astype(str)
            f.writelines(
                f"{lo + i},{stamps[i].replace('T', ' ')},{STATIONS[st[i]]},R{riders[i]:06d},{minutes[i]:.1f},{fare[i]}\n"
                for i in range(len(s)))


t_start = time.perf_counter()
write_log(LOG, N_ROWS, SEED)
print("1. A file that's \"too big\"")
show("rows written", f"{N_ROWS:,}")
show("file size on disk", f"{mb(LOG.stat().st_size):.1f} MB")
show("pretend memory budget", f"{BUDGET_MB:.1f} MB")
print("  (peaks are measured with tracemalloc, which also slows Python-heavy code several-fold,\n"
      "   so read the timings below as relative, not absolute)")
with open(LOG) as f:
    print("  first rows:")
    for _ in range(3):
        print("    " + f.readline().rstrip())

df, naive_peak, naive_s = peak_of(pd.read_csv, LOG)
in_frame = mb(df.memory_usage(deep=True).sum())
show("pd.read_csv(whole file): peak while loading", f"{naive_peak:.1f} MB  ({naive_s:.2f}s)")
show("the DataFrame afterwards (deep)", f"{in_frame:.1f} MB = {in_frame / mb(LOG.stat().st_size):.1f}x the file")
for col in df.columns:
    show(f"  column {col!r} ({df[col].dtype})", f"{mb(df[col].memory_usage(deep=True, index=False)):.1f} MB")

# The answers we'll keep checking against: computed the easy way, while we can.
TRUTH_COUNT = df.groupby("station").size()
TRUTH_MEAN = df.groupby("station")["minutes"].mean()
TRUTH_MEDIAN = df["minutes"].median()
TRUTH_RIDER = df.groupby("rider_id")["minutes"].sum()
TRUTH_RIDERS = df["rider_id"].nunique()
del df


# ---------------------------------------------------------------------------
# 2. Stream it
# A generator yields one row at a time; the loop keeps only what it needs:
# one count and one total per station. Memory doesn't depend on the file's
# length at all.
# ---------------------------------------------------------------------------
def rows(path):
    """Yield one row at a time as a list of strings: ride_id, start_time, station, rider_id, minutes, fare_kes."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # the header
        yield from reader


def per_station_stream(path):
    count, total = defaultdict(int), defaultdict(float)
    for _, _, station, _, minutes, _ in rows(path):
        count[station] += 1
        total[station] += float(minutes)
    return {s: (count[s], total[s] / count[s]) for s in count}


stream, stream_peak, stream_s = peak_of(per_station_stream, LOG)
print("\n2. Stream it (one row at a time)")
show("peak memory", f"{stream_peak:.2f} MB  ({stream_s:.2f}s)")
show("matches pandas on counts and means",
     all(stream[s][0] == TRUTH_COUNT[s] and abs(stream[s][1] - TRUTH_MEAN[s]) < 1e-9 for s in STATIONS))


# ---------------------------------------------------------------------------
# 3. Chunks
# pandas can read a file in pieces. Two things matter: the dtypes (strings as
# categories, numbers as small as they can honestly be), and how the partial
# results combine. Sums and counts add. Means and medians don't.
# ---------------------------------------------------------------------------
DTYPES = {"station": pd.CategoricalDtype(STATIONS), "minutes": "float32", "fare_kes": "int16"}
CHUNK = 12_500


def chunks(path, chunksize=CHUNK):
    return pd.read_csv(path, usecols=["station", "rider_id", "minutes", "fare_kes"],
                       dtype=DTYPES, chunksize=chunksize)


def per_station_chunks(path, chunksize=CHUNK):
    count = np.zeros(len(STATIONS), dtype=np.int64)
    total = np.zeros(len(STATIONS))
    chunk_means = []                         # the tempting shortcut, kept to compare
    tenths = np.zeros(1800, dtype=np.int64)  # minutes are recorded to 0.1, and capped below 180
    chunk_medians = []
    for c in chunks(path, chunksize):
        codes = c["station"].cat.codes.to_numpy()
        minutes = c["minutes"].to_numpy().astype(np.float64)
        n = np.bincount(codes, minlength=len(STATIONS))
        t = np.bincount(codes, weights=minutes, minlength=len(STATIONS))
        count += n
        total += t
        with np.errstate(invalid="ignore"):
            chunk_means.append(t / n)        # NaN for a station with no rides in this chunk
        tenths += np.bincount(np.rint(minutes * 10).astype(int), minlength=1800)
        chunk_medians.append(np.median(minutes))
    return count, total / count, np.nanmean(chunk_means, axis=0), tenths, chunk_medians


one_chunk = next(iter(chunks(LOG)))
(count, mean, mom, tenths, chunk_medians), chunk_peak, chunk_s = peak_of(per_station_chunks, LOG)
print(f"\n3. Chunks of {CHUNK:,} rows")
show("one chunk in memory, with these dtypes (deep)", f"{mb(one_chunk.memory_usage(deep=True).sum()):.2f} MB")
show("one chunk, if the dtypes had been left alone",
     f"{mb(pd.read_csv(LOG, nrows=CHUNK).memory_usage(deep=True).sum()):.2f} MB")
show("peak memory over the whole pass", f"{chunk_peak:.2f} MB  ({chunk_s:.2f}s)")
show("counts match", bool((count == TRUTH_COUNT[STATIONS].to_numpy()).all()))
err = pd.Series(mean - TRUTH_MEAN[STATIONS].to_numpy(), index=STATIONS).abs()
show("mean = total sum / total count: worst error", f"{err.max():.6f} min")
mom_err = pd.Series(mom - TRUTH_MEAN[STATIONS].to_numpy(), index=STATIONS)
show("mean of chunk means: worst error", f"{mom_err.abs().max():.2f} min ({mom_err.abs().idxmax()})")


def median_from_counts(counts):
    half = counts.sum() / 2
    c = counts.cumsum()
    lo, hi = np.searchsorted(c, half, "left"), np.searchsorted(c, half, "right")
    return (lo + hi) / 20 if counts.sum() % 2 == 0 and c[lo] == half else lo / 10


show("true median ride", f"{TRUTH_MEDIAN:.2f} min")
show("median of chunk medians", f"{np.median(chunk_medians):.2f} min")
show("median from 1,800 counters (one per 0.1 min)", f"{median_from_counts(tenths):.2f} min")


# ---------------------------------------------------------------------------
# 4. When the state itself grows
# Per-station totals have 12 keys forever. Per-rider totals have one key per
# rider, and riders keep turning up. Watch the dict grow, then spill to disk:
# hash each rider to one of P partition files (same rider, same file, always),
# then finish each partition on its own.
# ---------------------------------------------------------------------------
def per_rider_dict(path):
    total, sizes = defaultdict(float), []
    for i, (_, _, _, rider, minutes, _) in enumerate(rows(path)):
        total[rider] += float(minutes)
        if i % 30_000 == 0:
            sizes.append((i, len(total), tracemalloc.get_traced_memory()[0]))
    return total, sizes


def partition_of(key, p):
    return zlib.crc32(key.encode()) % p  # stable across runs and machines


def spill(path, p):
    files = [open(OUT / f"part-{k:02d}.csv", "w", newline="") for k in range(p)]
    for _, _, _, rider, minutes, _ in rows(path):
        files[partition_of(rider, p)].write(f"{rider},{minutes}\n")
    for f in files:
        f.close()


def finish(p, top=5):
    best, n_riders, largest = [], 0, 0
    for k in range(p):
        part = pd.read_csv(OUT / f"part-{k:02d}.csv", names=["rider_id", "minutes"])
        largest = max(largest, len(part))
        tot = part.groupby("rider_id")["minutes"].sum()
        n_riders += len(tot)
        best = sorted(best + list(tot.nlargest(top).items()), key=lambda kv: (-kv[1], kv[0]))[:top]
    return n_riders, best, largest


print("\n4. When the state itself grows (total minutes per rider)")
(rider_total, sizes), dict_peak, dict_s = peak_of(per_rider_dict, LOG)
for i, n, used in sizes[1::3] + [sizes[-1]]:
    show(f"  after {i:>7,} rows: {n:>6,} riders in the dict", f"{mb(used):.2f} MB")
show("peak memory, one dict for everyone", f"{dict_peak:.2f} MB  ({dict_s:.2f}s)")
show("distinct riders", f"{len(rider_total):,}")
del rider_total

P = 16
_, spill_peak, spill_s = peak_of(spill, LOG, P)
(n_riders, best, largest), finish_peak, finish_s = peak_of(finish, P)
show(f"spill into {P} partition files: peak", f"{spill_peak:.2f} MB  ({spill_s:.2f}s)")
show("finish one partition at a time: peak", f"{finish_peak:.2f} MB  ({finish_s:.2f}s)")
show("largest partition", f"{largest:,} rows (of {N_ROWS:,})")
show("distinct riders, summed over partitions", f"{n_riders:,}  (pandas said {TRUTH_RIDERS:,})")
truth_top = TRUTH_RIDER.sort_values(ascending=False, kind="stable").head(5)
show("top 5 riders by minutes match pandas",
     [r for r, _ in best] == list(truth_top.index) and np.allclose([m for _, m in best], truth_top.values))
for r, m in best[:3]:
    show(f"  {r}", f"{m:,.1f} min")


# ---------------------------------------------------------------------------
# 5. Reproducible
# An answer computed in pieces should not depend on how big the pieces were,
# which machine ran it, or which day. Four habits that make sure of it.
# ---------------------------------------------------------------------------
print("\n5. Reproducible")
print("  a) Total minutes, for three chunk sizes:")
for cs in [7_000, 25_000, 100_000]:
    f32 = np.float32(0)
    f64 = 0.0
    tenths_int = 0
    for c in chunks(LOG, cs):
        m = c["minutes"].to_numpy()
        f32 += m.sum(dtype=np.float32)
        f64 += m.astype(np.float64).sum()
        tenths_int += int(np.rint(m * 10).astype(np.int64).sum())
    print(f"     chunk {cs:>7,}: float32 {float(f32):>14,.2f}   float64 {float(f64)!r:>18}   integer tenths {tenths_int:>12,}")

print("  b) Python's built-in hash() of the same rider id, in three fresh processes:")
for seed in ["1", "2", "3"]:
    code = "print(hash('R000123') % 16, __import__('zlib').crc32(b'R000123') % 16)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONHASHSEED": seed}).stdout.split()
    print(f"     PYTHONHASHSEED={seed}: hash() puts it in partition {out[0]:>2}, crc32 in partition {out[1]:>2}")


def reservoir(path, k, seed):
    """A uniform random sample of k rows in one pass, without knowing the length."""
    rng = np.random.default_rng(seed)
    sample = []
    for i, r in enumerate(rows(path)):
        if i < k:
            sample.append(r)
        else:
            j = rng.integers(0, i + 1)  # keep row i with probability k / (i + 1)
            if j < k:
                sample[j] = r
    return sample


s1, s2 = reservoir(LOG, 1000, SEED), reservoir(LOG, 1000, SEED)
print("  c) A one-pass sample of 1,000 rows (reservoir sampling):")
show("   same seed, same sample", [r[0] for r in s1] == [r[0] for r in s2])
show("   sample mean ride vs the whole file",
     f"{np.mean([float(r[4]) for r in s1]):.2f} vs {TRUTH_MEAN.mul(TRUTH_COUNT).sum() / N_ROWS:.2f} min")


def sha256_of(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


manifest = {
    "input": LOG.name, "rows": N_ROWS, "bytes": LOG.stat().st_size, "sha256": sha256_of(LOG),
    "generator_seed": SEED, "chunk_rows": CHUNK, "partitions": P, "partition_hash": "zlib.crc32 % P",
    "result": {"distinct_riders": n_riders, "total_minutes_tenths": tenths_int,
               "top_riders": [[r, round(m, 1)] for r, m in best]},
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("  d) A manifest of what was run:")
show("   input sha256 (streamed, 1 MB at a time)", manifest["sha256"][:16] + "...")
show("   saved", "output/manifest.json")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
labels = ["read_csv\nwhole file", "stream\nrows", "chunks\n+ dtypes", "dict per\nrider", f"spill to\n{P} files", "finish\npartitions"]
peaks = [naive_peak, stream_peak, chunk_peak, dict_peak, spill_peak, finish_peak]
colors = ["tab:red" if p > BUDGET_MB else "tab:green" for p in peaks]
ax1.bar(labels, peaks, color=colors)
ax1.axhline(BUDGET_MB, color="k", ls="--", lw=1, label=f"pretend budget ({BUDGET_MB:.0f} MB)")
ax1.set_yscale("log")
ax1.set_ylabel("peak traced memory (MB, log scale)")
ax1.set_title("Same questions, very different memory")
ax1.tick_params(axis="x", labelsize=8)
ax1.legend(fontsize=8)
x = np.arange(len(STATIONS))
ax2.bar(x, mom_err.values, color="tab:orange", label="mean of chunk means")
ax2.bar(x, err.values, color="tab:blue", label="sum / count")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_xticks(x, STATIONS, rotation=45, ha="right", fontsize=8)
ax2.set_ylabel("error in mean ride (minutes)")
ax2.set_title("Combining chunk results: what adds and what doesn't")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "memory.png", dpi=120)
for k in range(P):
    (OUT / f"part-{k:02d}.csv").unlink()
print(f"\nSaved output/memory.png  (whole run: {time.perf_counter() - t_start:.1f}s)")
