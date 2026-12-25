#!/usr/bin/env python3
"""Plot six p50, p95, or p99 latency/throughput Pareto views from a sweep."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes


THROUGHPUTS = (
    ("request_rps", "Completed requests/s"),
    ("prefill_tps", "Prefill tokens/s"),
    ("decode_tps", "Decode tokens/s"),
)


def read_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]
    if not rows:
        raise ValueError(f"{path} contains no sweep rows")
    return rows


def plot_panel(
    axis: Axes,
    rows: list[dict[str, float]],
    throughput: str,
    latency: str,
) -> None:
    x = [row[f"{throughput}_median"] for row in rows]
    y = [row[f"{latency}_median"] for row in rows]
    xerr = [
        [value - row[f"{throughput}_min"] for value, row in zip(x, rows)],
        [row[f"{throughput}_max"] - value for value, row in zip(x, rows)],
    ]
    yerr = [
        [value - row[f"{latency}_min"] for value, row in zip(y, rows)],
        [row[f"{latency}_max"] - value for value, row in zip(y, rows)],
    ]

    axis.errorbar(
        x,
        y,
        xerr=xerr,
        yerr=yerr,
        fmt="none",
        ecolor="#aab2bd",
        elinewidth=1,
        capsize=2,
        alpha=0.8,
        zorder=1,
    )
    frontier_key = f"pareto_{throughput}_{latency}"
    dominated = [row for row in rows if not bool(row[frontier_key])]
    frontier = sorted(
        (row for row in rows if bool(row[frontier_key])),
        key=lambda row: row[f"{throughput}_median"],
    )
    if dominated:
        axis.scatter(
            [row[f"{throughput}_median"] for row in dominated],
            [row[f"{latency}_median"] for row in dominated],
            marker="o",
            color="#9aa0a6",
            s=28,
            label="Dominated",
            zorder=2,
        )
    axis.plot(
        [row[f"{throughput}_median"] for row in frontier],
        [row[f"{latency}_median"] for row in frontier],
        "o-",
        color="#1769aa",
        linewidth=1.8,
        markersize=5,
        label="Pareto frontier",
        zorder=3,
    )
    for row in rows:
        axis.annotate(
            f"{row['target_rps']:g}",
            (row[f"{throughput}_median"], row[f"{latency}_median"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color="#343a40",
        )
    axis.grid(True, which="both", linewidth=0.5, alpha=0.3)
    axis.set_axisbelow(True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "pareto/full",
        help="directory containing aggregate.csv",
    )
    parser.add_argument(
        "--basename",
        help="output basename inside INPUT_DIR (default: pareto_p{percentile})",
    )
    parser.add_argument(
        "--percentile",
        type=int,
        choices=(50, 95, 99),
        default=95,
        help="latency percentile to plot (default: 95)",
    )
    args = parser.parse_args()
    rows = read_rows(args.input_dir / "aggregate.csv")
    latencies = (
        (f"ttft_p{args.percentile}_ms", f"p{args.percentile} TTFT (ms)"),
        (f"tpot_p{args.percentile}_ms", f"p{args.percentile} TPOT (ms/token)"),
    )

    plt.rcParams.update({
        "font.size": 9,
        "axes.titleweight": "semibold",
        "svg.hashsalt": "illm-pareto",
    })
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row_index, (latency, latency_label) in enumerate(latencies):
        for column_index, (throughput, throughput_label) in enumerate(THROUGHPUTS):
            axis = axes[row_index][column_index]
            plot_panel(axis, rows, throughput, latency)
            axis.set_xlabel(throughput_label)
            axis.set_ylabel(latency_label)
            axis.set_title(
                f"{throughput_label} vs. "
                f"{latency_label.removeprefix(f'p{args.percentile} ')}"
            )
            if row_index == 0 and column_index == 0:
                axis.legend(loc="best", frameon=True, fontsize=8)

    figure.suptitle(
        "Qwen3-30B-A3B-FP8 on H100 NVL: Azure-arrival online serving\n"
        "labels are offered requests/s; error bars span observed repeats",
        fontsize=13,
        fontweight="semibold",
    )
    for extension, dpi in (("png", 180), ("svg", 120)):
        basename = args.basename or f"pareto_p{args.percentile}"
        output = args.input_dir / f"{basename}.{extension}"
        metadata = {"Date": None} if extension == "svg" else None
        figure.savefig(output, dpi=dpi, metadata=metadata)
        print(output)
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
