#!/usr/bin/env python3
"""Build publication figures from committed results; never substitute example data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"

RED = "#CD0038"
BLUE = "#27647F"
GREY = "#B4BAC4"
TEAL = "#1BAF7A"
AMBER = "#EDA100"
INK = "#1F2328"
FACE = "#FAFAFB"

MODE_NAMES = {
    "single": "A  Single\nagent",
    "llm_review": "B  LLM review\nonly",
    "full": "C  Full\ncouncil",
    "full_tools": "D  Full council\n+ tools",
}
MODES = tuple(MODE_NAMES)
MARKERS = dict(zip(MODES, ("o", "s", "^", "D")))

METRIC_COLUMNS = {
    "valid": ("valid_metric", "valid", "validation_metric"),
    "baseline_valid": ("baseline_valid_metric", "baseline_valid"),
    "holdout": ("holdout_metric", "holdout"),
    "baseline_holdout": ("baseline_holdout_metric", "baseline_holdout"),
}


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": FACE,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "grid.color": GREY,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
        }
    )


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def load_json(name):
    with (RESULTS / name).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{name}: expected a JSON object")
    return data


def number(value):
    """Return a finite number or None; do not silently turn missing data into zero."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("expected a number, not a boolean")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite value: {value!r}")
    return result


def csv_number(value):
    if value is None or value.strip().lower() in {"", "none", "null", "nan", "n/a"}:
        return None
    return number(value)


def total(values):
    values = [number(value) for value in values]
    return None if any(value is None for value in values) else sum(values)


def difference(left, right):
    left, right = number(left), number(right)
    return None if left is None or right is None else left - right


def ratio(numerator, denominator):
    numerator, denominator = number(numerator), number(denominator)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def formatted(value, spec=",.0f"):
    value = number(value)
    return "n/a" if value is None else format(value, spec)


def dollars(value):
    value = number(value)
    return "n/a" if value is None else f"${value:,.2f}"


def thousands(value):
    value = number(value)
    return "n/a" if value is None else f"{value / 1000:,.1f}k"


def modes_data():
    modes = load_json("ablation.json")["modes"]
    return [modes.get(mode, {}) for mode in MODES]


def style_axis(ax, *, counts=False):
    ax.set_facecolor(FACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", length=0)
    if counts:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def mode_ticks(ax):
    ax.set_xticks(range(len(MODES)))
    ax.set_xticklabels([MODE_NAMES[mode] for mode in MODES])
    ax.set_xlim(-0.5, len(MODES) - 0.5)


def pad_vertical(ax, fraction=0.3, *, nonnegative=True):
    low, high = ax.get_ylim()
    if nonnegative:
        low = 0
    span = high - low
    ax.set_ylim(low, high + span * fraction)


def bar_value(
    ax,
    x,
    value,
    color,
    *,
    width=0.6,
    formatter=formatted,
    error=None,
    rotation=0,
):
    value = number(value)
    if value is None:
        ax.annotate(
            "n/a",
            (x, 0),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=rotation,
        )
        return

    error = number(error)
    if error is not None and error < 0:
        raise ValueError("error-bar magnitude must be nonnegative")
    kwargs = {}
    if error is not None:
        kwargs.update(yerr=error, capsize=3, ecolor=INK)
    ax.bar(x, value, width=width, color=color, edgecolor="none", **kwargs)

    endpoint = value
    if error is not None:
        endpoint += error if value >= 0 else -error
    ax.annotate(
        formatter(value),
        (x, endpoint),
        xytext=(0, 3 if value >= 0 else -3),
        textcoords="offset points",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=8,
        rotation=rotation,
    )


def stacked_bar(ax, position, values, colors, *, horizontal=False):
    """Do not draw an apparently complete stack when any component is unknown."""
    values = [number(value) for value in values]
    if any(value is None for value in values):
        if horizontal:
            ax.annotate(
                "n/a",
                (0, position),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        else:
            ax.annotate(
                "n/a",
                (position, 0),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        return None
    if any(value < 0 for value in values):
        raise ValueError("stacked counts must be nonnegative")

    bottom = 0
    for value, color in zip(values, colors):
        if horizontal:
            ax.barh(
                position, value, left=bottom, height=0.6,
                color=color, edgecolor="none",
            )
        else:
            ax.bar(
                position, value, bottom=bottom, width=0.6,
                color=color, edgecolor="none",
            )
        if value > 0:
            x, y = (
                (bottom + value / 2, position)
                if horizontal else (position, bottom + value / 2)
            )
            ax.text(
                x, y, formatted(value),
                ha="center", va="center", fontsize=8,
                color=INK if color == GREY else "white",
            )
        bottom += value

    if bottom == 0:
        ax.annotate(
            "0",
            (0, position) if horizontal else (position, 0),
            xytext=(3, 0) if horizontal else (0, 3),
            textcoords="offset points",
            ha="left" if horizontal else "center",
            va="center" if horizontal else "bottom",
            fontsize=8,
        )
    return bottom


def save_figure(fig, out, filename):
    path = out / filename
    # Preserve the requested physical dimensions rather than applying tight cropping.
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.set_axis_off()

    ax.text(
        0.2, 4.0, "One council session",
        fontsize=12, fontweight="bold", va="center",
    )

    def box(x, y, width, height, text, color=None):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.025,rounding_size=0.06",
            facecolor=color or FACE,
            edgecolor=color or GREY,
            linewidth=1,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=8,
            color="white" if color else INK,
            zorder=4,
        )
        return (x, y, width, height)

    def anchor(bounds, side):
        x, y, width, height = bounds
        return {
            "left": (x, y + height / 2),
            "right": (x + width, y + height / 2),
            "top": (x + width / 2, y + height),
            "bottom": (x + width / 2, y),
        }[side]

    def arrow(start, end):
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=9,
                linewidth=1, color=INK, shrinkA=3, shrinkB=3,
                zorder=2,
            )
        )

    def connect(first, second, first_side="right", second_side="left"):
        arrow(anchor(first, first_side), anchor(second, second_side))

    facts = box(
        0.05, 2.6, 1.43, 0.85,
        "Facts snapshot\n(market, forward, backtests)",
    )
    briefing = box(
        1.62, 2.6, 1.43, 0.85,
        "Briefing\ndata engineer, attribution,\nstrategist",
    )
    agenda = box(3.19, 2.6, 0.55, 0.85, "Agenda\nCIO")
    connect(facts, briefing)
    connect(briefing, agenda)

    ax.add_patch(
        FancyBboxPatch(
            (3.87, 0.9), 4.55, 2.85,
            boxstyle="round,pad=0.025,rounding_size=0.06",
            facecolor="none", edgecolor=GREY,
            linewidth=1, linestyle="--",
        )
    )
    ax.text(
        6.145, 3.58, "Debate round (repeat)",
        ha="center", va="center", fontsize=9, fontweight="bold",
    )
    propose = box(
        4.0, 2.6, 1.43, 0.85,
        "Propose\n2 researchers\n(+ backtest tools in D)",
    )
    evidence = box(5.59, 2.6, 1.1, 0.85, "Evidence &\nrevision")
    rank = box(6.85, 2.6, 1.4, 0.85, "Rank & normalise\nPM, quant dev")
    backtest = box(4.0, 1.15, 0.95, 0.85, "Backtest\nby code", RED)
    gates = box(5.1, 1.15, 0.95, 0.85, "Hard gates\nby code", RED)
    review = box(6.2, 1.15, 1.15, 0.85, "Review\n4 veto holders")
    judge = box(7.5, 1.15, 0.75, 0.85, "Judge")

    connect(agenda, propose)
    connect(propose, evidence)
    connect(evidence, rank)

    # Route the row transition through the empty aisle, not through any text.
    start = anchor(rank, "bottom")
    end = anchor(backtest, "top")
    ax.plot(
        [start[0], start[0], end[0]],
        [start[1], 2.3, 2.3],
        color=INK, linewidth=1, zorder=2,
    )
    arrow((end[0], 2.3), end)
    connect(backtest, gates)
    connect(gates, review)
    connect(review, judge)

    memo = box(8.62, 1.15, 1.25, 0.85, "Memo\nCIO")
    holdout = box(
        8.62, 0.35, 1.25, 0.55,
        "Holdout check\noffline, hidden", BLUE,
    )
    connect(judge, memo)
    connect(memo, holdout, "bottom", "top")

    ax.text(
        0.2, 0.12,
        "Red: decided by code. Blue: hidden from every agent. "
        "Output is a recommendation only.",
        fontsize=8, va="center",
    )
    return save_figure(fig, out, "fig_pipeline.png")


def fig_reliability(out):
    data = load_json("retrospective.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    style_axis(left, counts=True)
    style_axis(right)

    providers = ("openai", "claude", "perplexity")
    for position, provider in enumerate(providers):
        record = data["by_provider"].get(provider, {})
        calls = number(record.get("calls"))
        errors = number(record.get("errors"))
        height = stacked_bar(
            left, position, [difference(calls, errors), errors], [BLUE, RED]
        )
        rate = ratio(errors, calls)
        left.annotate(
            f"{formatted(rate, '.1%')} errors",
            (position, height if height is not None else 0),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )

    left.set_xticks(range(len(providers)), providers)
    left.set_ylabel("Calls")
    left.set_title(
        f"LLM calls by vendor, {formatted(data['sessions'].get('total'))} sessions"
    )
    pad_vertical(left)

    monthly = data["monthly"]
    months = sorted(monthly)
    positions = list(range(len(months)))
    cost_axis = right.twinx()
    style_axis(cost_axis)
    cost_axis.grid(False)
    cost_axis.set_ylabel("Cost (USD)")
    cost_axis.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    right.set_zorder(cost_axis.get_zorder() + 1)
    right.patch.set_visible(False)

    rates = []
    for position, month in zip(positions, months):
        record = monthly[month]
        bar_value(
            cost_axis, position, record.get("cost_usd"), GREY,
            formatter=dollars,
        )
        rate = number(record.get("error_rate"))
        rates.append(math.nan if rate is None else rate)
        if rate is None:
            right.text(
                position, 0, "n/a", ha="center", va="bottom", fontsize=8,
            )

    right.plot(positions, rates, color=RED, marker="o", linewidth=2)
    right.set_xticks(positions, months)
    right.set_ylabel("Error rate")
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    right.set_title("Error rate and cost per month")
    pad_vertical(right)
    pad_vertical(cost_axis)

    fig.legend(
        handles=[
            Patch(facecolor=BLUE, label="Successful calls"),
            Patch(facecolor=RED, label="Failed calls"),
            Line2D([], [], color=RED, marker="o", label="Monthly error rate"),
            Patch(facecolor=GREY, label="Monthly cost"),
        ],
        loc="lower center", ncol=4,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return save_figure(fig, out, "fig_reliability.png")


def fig_reviews(out):
    data = load_json("retrospective.json")
    reviewers = ("execution", "cro", "validator", "compliance")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    style_axis(ax)
    omitted = []

    for position, reviewer in enumerate(reviewers):
        record = data["reviews"].get(reviewer, {})
        vetoes = number(record.get("vetoes"))
        failed = number(record.get("failed_call_pass"))
        no_reply = number(record.get("no_reply_pass"))
        genuine = difference(
            record.get("reviews"), total([vetoes, failed, no_reply])
        )
        stacked_bar(
            ax, position, [vetoes, genuine, failed], [RED, BLUE, GREY],
            horizontal=True,
        )
        if no_reply is not None and no_reply > 0:
            omitted.append(f"{reviewer}: {formatted(no_reply)}")

    ax.set_yticks(range(len(reviewers)), reviewers)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Reviews")
    ax.set_title(
        "What the four veto holders actually returned "
        f"({formatted(data['proposals'].get('total'))} proposals)"
    )
    fig.legend(
        handles=[
            Patch(facecolor=RED, label="Vetoes"),
            Patch(facecolor=BLUE, label="Genuine passes"),
            Patch(facecolor=GREY, label="Pass recorded after a failed call"),
        ],
        loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, 0.06 if omitted else 0),
    )
    if omitted:
        fig.text(
            0.5, 0.02, "No-reply passes excluded: " + "; ".join(omitted),
            ha="center", fontsize=8,
        )
    fig.tight_layout(rect=(0, 0.2 if omitted else 0.12, 1, 1))
    return save_figure(fig, out, "fig_reviews.png")


def fig_ablation(out):
    records = modes_data()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    style_axis(left, counts=True)
    style_axis(right)

    for position, record in enumerate(records):
        height = stacked_bar(
            left, position,
            [record.get("true_adoptions"), record.get("false_adoptions")],
            [BLUE, RED],
        )
        left.annotate(
            f"tested: {formatted(record.get('proposals_tested'))}",
            (position, height if height is not None else 0),
            xytext=(0, 15), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )
        bar_value(
            right, position, record.get("false_adoption_rate"), RED,
            formatter=lambda value: formatted(value, ".1%"),
        )

    for ax in (left, right):
        mode_ticks(ax)
        pad_vertical(ax)

    left.set_ylabel("Recommended proposals")
    left.set_title("Recommended proposals checked\non the hidden holdout")
    right.set_title("False-adoption rate")
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, label="True adoptions"),
            Patch(facecolor=RED, label="False adoptions"),
        ],
        loc="lower center", ncol=2,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return save_figure(fig, out, "fig_ablation.png")


def fig_cost(out):
    records = modes_data()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    style_axis(left)
    style_axis(right)
    missing_std = []

    for position, (mode, record) in enumerate(zip(MODES, records)):
        color = GREY if mode == "single" else BLUE
        mean = record.get("cost_usd_mean")
        std = record.get("cost_usd_std")
        bar_value(
            left, position, mean, color, formatter=dollars, error=std,
        )
        bar_value(
            right, position, record.get("tokens_in_mean"), color,
            formatter=thousands,
        )
        if mean is not None and std is None:
            missing_std.append(MODE_NAMES[mode].split()[0])

    for ax in (left, right):
        mode_ticks(ax)
        pad_vertical(ax)
    left.set_title("Cost per session (USD)")
    left.yaxis.set_major_formatter(StrMethodFormatter("${x:,.2f}"))
    right.set_title("Input tokens per session")
    right.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda value, _: f"{value / 1000:g}k")
    )
    note = "Error bars: reported standard deviation."
    if missing_std:
        note += " Standard deviation n/a: " + ", ".join(missing_std) + "."
    fig.text(0.5, 0.02, note, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_figure(fig, out, "fig_cost.png")


def fig_holdout(out):
    source = RESULTS / "ablation_proposals.csv"
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        columns = {}
        missing = []
        for metric, candidates in METRIC_COLUMNS.items():
            match = next((name for name in candidates if name in header), None)
            if match is None:
                missing.append(" / ".join(candidates))
            else:
                columns[metric] = match

        missing.extend(
            name for name in ("mode", "system", "action", "pre_decision")
            if name not in header
        )
        if missing:
            warn(
                f"skipping fig_holdout.png: {source.name} lacks columns: "
                + "; ".join(missing)
            )
            return None
        rows = list(reader)

    tune_rows = [
        row for row in rows
        if row["action"].strip() == "tune"
        and row["system"].strip() in {"range", "trend"}
    ]
    points = {"range": [], "trend": []}
    incomplete = {"range": 0, "trend": 0}

    for row in tune_rows:
        system = row["system"].strip()
        mode = row["mode"].strip()
        if mode not in MARKERS:
            raise ValueError(f"{source.name}: unsupported mode {mode!r}")
        try:
            metrics = {
                metric: csv_number(row[column])
                for metric, column in columns.items()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{source.name}: invalid metric for proposal {row.get('pid', '')!r}"
            ) from exc

        if any(value is None for value in metrics.values()):
            incomplete[system] += 1
            continue
        points[system].append(
            (
                mode,
                row["pre_decision"].strip() == "adopt",
                metrics["valid"] - metrics["baseline_valid"],
                metrics["holdout"] - metrics["baseline_holdout"],
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, system in zip(axes, ("range", "trend")):
        style_axis(ax)
        ax.axhline(0, color=GREY, linestyle="--", linewidth=1)
        ax.axvline(0, color=GREY, linestyle="--", linewidth=1)
        for mode in MODES:
            # Draw recommendations last so overlapping reference points do not hide them.
            for adopted in (False, True):
                selected = [
                    point for point in points[system]
                    if point[0] == mode and point[1] == adopted
                ]
                if selected:
                    ax.scatter(
                        [point[2] for point in selected],
                        [point[3] for point in selected],
                        color=RED if adopted else GREY,
                        marker=MARKERS[mode],
                        edgecolors="white",
                        linewidths=0.5,
                        zorder=4 if adopted else 3,
                    )

        if not points[system]:
            message = (
                "no complete tune metrics (n/a)"
                if incomplete[system] else "no tune proposals"
            )
            ax.text(
                0.5, 0.5, message, transform=ax.transAxes,
                ha="center", va="center", fontsize=9,
                bbox={"facecolor": FACE, "edgecolor": "none"},
            )
        if incomplete[system]:
            ax.text(
                0.03, 0.97,
                f"n/a metrics: {formatted(incomplete[system])} proposals omitted",
                transform=ax.transAxes, ha="left", va="top", fontsize=8,
            )
            warn(
                f"fig_holdout.png: omitted {incomplete[system]} {system} "
                "tune proposals with missing metrics"
            )
        ax.set_title(system.capitalize())
        ax.set_xlabel("Validation improvement\n(proposal − baseline)")
        ax.set_ylabel("Holdout improvement\n(proposal − baseline)")
        ax.margins(0.15)

    handles = [
        Line2D(
            [], [], marker=MARKERS[mode], color=INK, linestyle="none",
            label=MODE_NAMES[mode].replace("\n", " "),
        )
        for mode in MODES
    ]
    handles.extend(
        [
            Patch(facecolor=RED, label="Pre-decision: adopt"),
            Patch(facecolor=GREY, label="Other pre-decisions"),
        ]
    )
    fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    return save_figure(fig, out, "fig_holdout.png")


def fig_baselines(out):
    strategies = load_json("baselines.json")["range"]
    if not strategies:
        raise ValueError("baselines.json: range contains no strategies")

    names = list(strategies)
    periods = ("train", "valid", "holdout")
    colors = (GREY, BLUE, RED)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    style_axis(ax)
    width = 0.25

    for period_index, (period, color) in enumerate(zip(periods, colors)):
        for position, strategy in enumerate(names):
            record = strategies[strategy].get(period) or {}
            bar_value(
                ax,
                position + (period_index - 1) * width,
                record.get("pnl_usd"),
                color,
                width=width,
                formatter=lambda value: formatted(value, ",.1f"),
                rotation=90,
            )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("Baseline PnL (USD)")
    ax.set_title("Baseline PnL of the range strategies by period")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.axhline(0, color=GREY, linewidth=0.5)
    low, high = ax.get_ylim()
    span = high - low
    ax.set_ylim(low - span * 0.2, high + span * 0.2)
    fig.legend(
        handles=[
            Patch(facecolor=color, label=period)
            for period, color in zip(periods, colors)
        ],
        loc="lower center", ncol=3,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return save_figure(fig, out, "fig_baselines.png")


def fig_summary(out):
    retrospective = load_json("retrospective.json")
    ablation = load_json("ablation.json")["modes"]
    error_rate = ratio(
        retrospective.get("total_errors"), retrospective.get("total_calls")
    )
    adopted = retrospective["proposals"]["by_decision"].get("adopt")
    unreviewed = retrospective.get("unreviewed_adoptions")
    rebuilt = [ablation.get(mode, {}) for mode in ("full", "full_tools")]
    errors = total(record.get("errors_total") for record in rebuilt)
    sessions = total(record.get("sessions") for record in rebuilt)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.text(
        0.5, 0.95, "The whole study in one picture",
        ha="center", va="center", fontsize=12, fontweight="bold",
    )

    def header(x, color, title):
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.72), 0.38, 0.15,
                boxstyle="round,pad=0.01,rounding_size=0.015",
                facecolor=color, edgecolor="none",
            )
        )
        ax.text(
            x + 0.19, 0.795, title,
            ha="center", va="center", color="white",
            fontsize=12, fontweight="bold",
        )

    header(0.05, RED, "Original council\n3 vendors, fail-open")
    header(0.57, BLUE, "Rebuilt council\nOpenAI primary, fail-closed")
    ax.add_patch(
        FancyArrowPatch(
            (0.45, 0.795), (0.55, 0.795),
            arrowstyle="-|>", mutation_scale=16, color=INK, linewidth=2,
        )
    )
    ax.text(
        0.24, 0.66, f"{formatted(error_rate, '.0%')} of LLM calls failed",
        ha="center", va="center", fontsize=12, color=RED, fontweight="bold",
    )
    ax.text(
        0.24, 0.56,
        f"{formatted(unreviewed)} of {formatted(adopted)} adoptions passed\n"
        "with >= 2 reviewers unreachable",
        ha="center", va="center", fontsize=9,
    )
    ax.text(
        0.76, 0.66,
        f"{formatted(errors)} failed calls in {formatted(sessions)} sessions",
        ha="center", va="center", fontsize=12, color=BLUE, fontweight="bold",
    )
    ax.text(
        0.76, 0.56, "Full council + full council with tools",
        ha="center", va="center", fontsize=9,
    )

    for position, mode in enumerate(MODES):
        x = 0.04 + position * 0.24
        color = GREY if mode == "single" else BLUE
        record = ablation.get(mode, {})
        ax.add_patch(
            Rectangle(
                (x, 0.08), 0.22, 0.33,
                facecolor=FACE, edgecolor=GREY, linewidth=0.5,
            )
        )
        ax.add_patch(
            Rectangle(
                (x, 0.395), 0.22, 0.015,
                facecolor=color, edgecolor="none",
            )
        )
        ax.text(
            x + 0.11, 0.34, MODE_NAMES[mode],
            ha="center", va="center", fontsize=12, fontweight="bold",
        )
        ax.text(
            x + 0.015, 0.235,
            f"recommended: {formatted(record.get('recommended'))}",
            ha="left", va="center", fontsize=9,
        )
        ax.text(
            x + 0.015, 0.175,
            f"false adoptions: {formatted(record.get('false_adoptions'))}",
            ha="left", va="center", fontsize=9, color=RED,
        )
        ax.text(
            x + 0.015, 0.115,
            f"cost / session: {dollars(record.get('cost_usd_mean'))}",
            ha="left", va="center", fontsize=9,
        )

    return save_figure(fig, out, "fig_summary.png")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate paper, slide and poster figures from committed results."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "figures",
        metavar="DIR",
        help="output directory (default: ROOT/docs/figures)",
    )
    args = parser.parse_args(argv)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    configure_style()

    figures = (
        fig_pipeline,
        fig_reliability,
        fig_reviews,
        fig_ablation,
        fig_cost,
        fig_holdout,
        fig_baselines,
        fig_summary,
    )
    failed = False
    for build in figures:
        try:
            path = build(out)
            if path is not None:
                print(path)
            else:
                failed = True
        except Exception as exc:
            failed = True
            warn(f"{build.__name__}.png not written: {type(exc).__name__}: {exc}")
        finally:
            plt.close("all")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
