import sqlite3
import sys


def busy(kernels, low, high):
    intervals = []
    for start, end in kernels:
        if end > low and start < high:
            intervals.append((max(start, low), min(end, high)))
    return intervals


def total(intervals):
    length = 0
    for start, end in intervals:
        length += end - start
    return length


def overlap(first, second):
    shared = 0
    for start, end in first:
        for other_start, other_end in second:
            shared += max(0, min(end, other_end) - max(start, other_start))
    return shared


db = sqlite3.connect(sys.argv[1])
calls = db.execute(
    "select coalesce(text, value), start, end from NVTX_EVENTS left join StringIds on textId = id "
    "where end is not null order by start").fetchall()
kernel_query = "select start, end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = ? and end > ? and start < ?"
copy_query = ("select start, end, srcDeviceId from CUPTI_ACTIVITY_KIND_MEMCPY "
              "where copyKind = 10 and start >= ? and end <= ? order by start")  # GPU to GPU

results = {}
for name, call_start, call_end in calls:
    if not name.startswith(("prefill", "decode")):
        continue
    gpu0 = db.execute(kernel_query, (0, call_start, call_end)).fetchall()
    gpu1 = db.execute(kernel_query, (1, call_start, call_end)).fetchall()
    sums = results.setdefault(name, [0, 0, 0, 0, 0, 0])
    round_start = None
    for start, end, source in db.execute(copy_query, (call_start, call_end)):
        if source == 0:
            if round_start is None:
                round_start = start
            continue
        near = busy(gpu0, round_start, end)
        far = busy(gpu1, round_start, end)
        sums[0] += 1
        sums[1] += end - round_start
        sums[2] += total(near)
        sums[3] += total(far)
        sums[4] += overlap(near, far)
        sums[5] += abs(total(near) - total(far))
        round_start = None

print("call rounds round_ms gpu0_ms gpu1_ms both_ms idle_ms idle%")
for name, sums in results.items():
    rounds, round_ns, gpu0_ns, gpu1_ns, both_ns, idle_ns = sums
    print(name, rounds, round(round_ns / 1e6, 1), round(gpu0_ns / 1e6, 1), round(gpu1_ns / 1e6, 1),
          round(both_ns / 1e6, 1), round(idle_ns / 1e6, 1), round(100 * idle_ns / max(round_ns, 1), 1))
