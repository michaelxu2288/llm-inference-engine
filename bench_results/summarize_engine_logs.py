#!/usr/bin/env python3
"""Extract cache and executed-prefill counters from sweep server logs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


FIELD = re.compile(r"([a-z_]+)=([^\s]+)")
COUNTERS = (
    "prefix_hits",
    "hit_requests",
    "hit_tokens",
    "admitted_requests",
    "admitted_prompt_tokens",
    "evictions",
    "executed_prefill_tokens",
    "peak_active_blocks",
    "peak_cached_blocks",
    "peak_valid_tokens",
)


def summarize_log(path: Path) -> dict[str, int | float | str]:
    maxima = {field: 0 for field in COUNTERS}
    # Older lifetime-reservation logs did not have active-request preemption.
    maxima["preemptions"] = 0
    records = 0
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if "[engine]" not in line:
                continue
            values = dict(FIELD.findall(line))
            if not all(field in values for field in COUNTERS):
                continue
            records += 1
            for field in COUNTERS:
                maxima[field] = max(maxima[field], int(values[field]))
            maxima["preemptions"] = max(maxima["preemptions"], int(values.get("preemptions", 0)))
    if records == 0:
        raise ValueError(
            f"{path} has no complete [engine] records; run the sweep with "
            "--log-engine-stats"
        )
    admitted_requests = maxima["admitted_requests"]
    admitted_tokens = maxima["admitted_prompt_tokens"]
    result: dict[str, int | float | str] = {
        "server_log": str(path),
        "engine_records": records,
        **maxima,
        "request_hit_rate": (
            maxima["hit_requests"] / admitted_requests if admitted_requests else 0.0
        ),
        "token_hit_rate": (
            maxima["hit_tokens"] / admitted_tokens if admitted_tokens else 0.0
        ),
    }
    tag = path.stem.removeprefix("server_")
    summary_path = path.with_name(f"summary_{tag}.json")
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        wall_s = float(summary["phases"]["wall_s"])
        result["benchmark_wall_s"] = wall_s
        result["executed_prefill_tokens_per_wall_second"] = (
            maxima["executed_prefill_tokens"] / wall_s if wall_s else 0.0
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("server_r*.log"))
    if not paths:
        raise SystemExit(f"no server_r*.log files found in {args.input_dir}")
    try:
        runs = [summarize_log(path) for path in paths]
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    payload = {"schema": "illm-engine-stats-v1", "runs": runs}
    output = args.output or args.input_dir / "engine_stats.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for run in runs:
        print(
            f"{Path(str(run['server_log'])).name}: "
            f"request hits={run['request_hit_rate']:.1%}, "
            f"token hits={run['token_hit_rate']:.1%}, "
            f"executed prefill={run['executed_prefill_tokens']}, "
            f"evictions={run['evictions']}, "
            f"preemptions={run['preemptions']}, "
            f"peak active/cached/valid={run['peak_active_blocks']}/"
            f"{run['peak_cached_blocks']}/{run['peak_valid_tokens']}"
        )
    print(f"Results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
