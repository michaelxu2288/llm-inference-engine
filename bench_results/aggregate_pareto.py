#!/usr/bin/env python3
"""Aggregate online benchmark results into drained-cohort Pareto data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


THROUGHPUT_METRICS = ("request_rps", "prefill_tps", "decode_tps")
LATENCY_METRICS = (
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "tpot_p99_ms",
)


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def read_results(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def summarize_run(summary_path: Path) -> dict:
    tag = summary_path.stem.removeprefix("summary_")
    results_path = summary_path.with_name(f"results_{tag}.jsonl")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema") != "illm-online-benchmark-v3":
        raise ValueError(f"{summary_path} is not a supported benchmark summary")
    if not results_path.is_file():
        raise ValueError(f"missing per-request results for {summary_path.name}")

    results = read_results(results_path)
    measured = [result for result in results if result["phase"] == "measure"]
    successful = [result for result in measured if result["success"]]
    warmup = summary["config"]["warmup_time_s"]
    measure = summary["config"]["measure_time_s"]
    measurement_end = warmup + measure
    final_completion = max(
        (result["completion_offset_s"] for result in measured
         if result["completion_offset_s"] is not None),
        default=measurement_end,
    )
    drained_cohort_s = max(measurement_end, final_completion) - warmup
    if drained_cohort_s <= 0:
        raise ValueError(f"invalid measurement cohort duration in {summary_path}")

    prompt_values = [result["prompt_tokens"] for result in successful]
    completion_values = [result["completion_tokens"] for result in successful]
    if any(value is None for value in prompt_values + completion_values):
        raise ValueError(f"incomplete token coverage in {summary_path}")
    dispatch_lags = [float(result["dispatch_lag_ms"]) for result in measured]
    repeat_text = tag.rsplit("_rep", 1)[-1]
    repeat = int(repeat_text) if repeat_text.isdigit() else 0

    return {
        "tag": tag,
        "target_rps": float(summary["config"]["request_rate"]),
        "repeat": repeat,
        "attempted": len(measured),
        "succeeded": len(successful),
        "failed": len(measured) - len(successful),
        "success_fraction": len(successful) / len(measured) if measured else 0.0,
        "drained_cohort_s": drained_cohort_s,
        "request_rps": len(successful) / drained_cohort_s,
        "prefill_tps": sum(prompt_values) / drained_cohort_s,
        "decode_tps": sum(completion_values) / drained_cohort_s,
        "ttft_p50_ms": summary["latency_ms"]["ttft"]["p50"],
        "ttft_p95_ms": summary["latency_ms"]["ttft"]["p95"],
        "ttft_p99_ms": summary["latency_ms"]["ttft"]["p99"],
        "tpot_p50_ms": summary["latency_ms"]["tpot"]["p50"],
        "tpot_p95_ms": summary["latency_ms"]["tpot"]["p95"],
        "tpot_p99_ms": summary["latency_ms"]["tpot"]["p99"],
        "e2e_p95_ms": summary["latency_ms"]["e2e"]["p95"],
        "dispatch_lag_p95_ms": percentile(dispatch_lags, 95),
        "completed_after_measurement": summary["requests"]["measured"][
            "completed_after_measurement"
        ],
        "peak_in_flight": summary["load"]["peak_in_flight"],
        "drain_s": summary["phases"]["drain_s"],
    }


def numeric_stats(rows: list[dict], field: str) -> tuple[float, float, float]:
    values = [float(row[field]) for row in rows]
    return statistics.median(values), min(values), max(values)


def is_pareto(rows: list[dict], row: dict, throughput: str, latency: str) -> bool:
    for candidate in rows:
        no_worse = (
            candidate[f"{throughput}_median"] >= row[f"{throughput}_median"]
            and candidate[f"{latency}_median"] <= row[f"{latency}_median"]
        )
        strictly_better = (
            candidate[f"{throughput}_median"] > row[f"{throughput}_median"]
            or candidate[f"{latency}_median"] < row[f"{latency}_median"]
        )
        if candidate is not row and no_worse and strictly_better:
            return False
    return True


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["target_rps"]].append(row)
    aggregated = []
    fields = (
        "success_fraction", "drained_cohort_s", "request_rps", "prefill_tps",
        "decode_tps", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
        "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms", "e2e_p95_ms",
        "dispatch_lag_p95_ms", "drain_s",
    )
    for rate, group in sorted(groups.items()):
        row = {
            "target_rps": rate,
            "repeats": len(group),
            "attempted_total": sum(item["attempted"] for item in group),
            "succeeded_total": sum(item["succeeded"] for item in group),
            "failed_total": sum(item["failed"] for item in group),
            "peak_in_flight_max": max(item["peak_in_flight"] for item in group),
        }
        for field in fields:
            median, minimum, maximum = numeric_stats(group, field)
            row[f"{field}_median"] = median
            row[f"{field}_min"] = minimum
            row[f"{field}_max"] = maximum
        aggregated.append(row)

    for row in aggregated:
        for throughput in THROUGHPUT_METRICS:
            for latency in LATENCY_METRICS:
                row[f"pareto_{throughput}_{latency}"] = int(
                    is_pareto(aggregated, row, throughput, latency)
                )
    return aggregated


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict]) -> None:
    print(
        "target  success  req/s  prefill tok/s  decode tok/s  "
        "p95 TTFT  p95 TPOT  drain"
    )
    for row in rows:
        print(
            f"{row['target_rps']:>6g}  "
            f"{100 * row['success_fraction_median']:>6.1f}%  "
            f"{row['request_rps_median']:>5.2f}  "
            f"{row['prefill_tps_median']:>13.0f}  "
            f"{row['decode_tps_median']:>12.0f}  "
            f"{row['ttft_p95_ms_median']:>9.1f}  "
            f"{row['tpot_p95_ms_median']:>9.1f}  "
            f"{row['drain_s_median']:>5.1f}s"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "pareto/full",
    )
    args = parser.parse_args()
    summaries = sorted(args.input_dir.glob("summary_r*.json"))
    if not summaries:
        raise SystemExit(f"no sweep summaries found in {args.input_dir}")
    run_rows = [summarize_run(path) for path in summaries]
    aggregate_rows = aggregate(run_rows)
    write_csv(args.input_dir / "runs.csv", run_rows)
    write_csv(args.input_dir / "aggregate.csv", aggregate_rows)
    (args.input_dir / "aggregate.json").write_text(
        json.dumps(aggregate_rows, indent=2) + "\n", encoding="utf-8"
    )
    print_table(aggregate_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
