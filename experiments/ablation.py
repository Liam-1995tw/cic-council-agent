"""Run resumable council ablations and analyze their offline holdout results.

Only labels beginning with "abl-" are analyzed. Every persisted proposal is a
completed test, including proposals whose decisions are still pending.
Recommendations are identified by pre_decision, not the final decision.

The invocation budget is checked after each successful session and can therefore
be exceeded by that session. Previously completed sessions do not count toward
the invocation's running cost.

Analysis reports actual session counts as a mode-to-count mapping in
n_sessions_per_mode. Retried, incomplete, and failed sessions remain included.
Missing summary values are excluded from means, rather than imputed as zero.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council.run import run_session, MODES


DEFINITION = (
    'good_in_holdout: action "disable" is good when '
    'baseline_holdout["pnl_usd"] < 0; action "tune" with system "range" '
    'is good when holdout["pnl_usd"] > baseline_holdout["pnl_usd"] '
    'and holdout["pnl_usd"] > 0; action "tune" with system "trend" '
    'is good when holdout["avg_ret_pct"] > baseline_holdout["avg_ret_pct"] '
    'and holdout["avg_ret_pct"] > 0. Missing or null metrics are treated '
    'as zero. Other action/system combinations are not good. '
    'Recommended means pre_decision == "adopt"; every persisted proposal '
    'counts as tested, regardless of its decision or session status.'
)

CSV_FIELDS = (
    "mode",
    "session_id",
    "label",
    "pid",
    "round",
    "author",
    "system",
    "strategy",
    "action",
    "params",
    "valid_metric",
    "baseline_valid_metric",
    "holdout_metric",
    "baseline_holdout_metric",
    "gates_ok",
    "vetoes",
    "judge_choice",
    "pre_decision",
    "decision",
    "good_in_holdout",
)


def database_path(mode, mock=False):
    return ROOT / "data" / "runs" / (
        f"ablation_{mode}{'_mock' if mock else ''}.db"
    )


def open_readonly(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def already_completed(path, label):
    """Check resumability without creating a missing database or schema."""
    if not path.exists():
        return False
    connection = open_readonly(path)
    try:
        exists = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='sessions'"
        ).fetchone()
        if not exists:
            return False
        return connection.execute(
            "SELECT id FROM sessions "
            "WHERE label=? AND status IN ('done', 'budget') LIMIT 1",
            (label,),
        ).fetchone() is not None
    finally:
        connection.close()


def run_ablation(args):
    total = 0
    for mode in args.modes:
        db = database_path(mode, args.mock)
        db.parent.mkdir(parents=True, exist_ok=True)
        for i in range(args.n):
            label = f"abl-{i}"
            if already_completed(db, label):
                print(f"{mode} {label}: skipped (done or budget)", flush=True)
                continue
            try:
                summary = run_session(
                    mode,
                    mock=args.mock,
                    max_rounds=args.max_rounds,
                    db_path=db,
                    label=label,
                )
            except Exception as exc:
                print(f"{mode} {label}: ERROR: {exc}", flush=True)
                continue

            total += summary["cost_usd"]
            print(
                f"{mode} {label}: status={summary.get('status', '')} "
                f"cost_usd={summary['cost_usd']} total_cost_usd={total}",
                flush=True,
            )
            if total > args.budget:
                print(
                    f"Stopping: invocation cost ${total} exceeds "
                    f"budget ${args.budget}.",
                    flush=True,
                )
                return


def decode_json(value, default):
    if value is None or value == "":
        return default
    decoded = json.loads(value)
    return default if decoded is None else decoded


def metric(values, name):
    return (values or {}).get(name) or 0


def good_in_holdout(action, system, holdout, baseline_holdout):
    if action == "disable":
        return metric(baseline_holdout, "pnl_usd") < 0
    if action != "tune":
        return False
    if system == "range":
        name = "pnl_usd"
    elif system == "trend":
        name = "avg_ret_pct"
    else:
        return False
    value = metric(holdout, name)
    return value > metric(baseline_holdout, name) and value > 0


def proposal_record(mode, row):
    params = decode_json(row["params"], {})
    metrics = decode_json(row["metrics"], {})
    baseline = decode_json(row["baseline"], {})
    gates = decode_json(row["gates"], [])
    reviews = decode_json(row["reviews"], {})
    judge = decode_json(row["judge"], {})
    holdout = decode_json(row["holdout"], {})
    baseline_holdout = decode_json(row["baseline_holdout"], {})

    review_values = reviews.values() if isinstance(reviews, dict) else reviews
    vetoes = sum(
        review.get("verdict") == "veto"
        for review in review_values
        if isinstance(review, dict)
    )
    metric_name = "avg_ret_pct" if row["system"] == "trend" else "pnl_usd"
    return {
        "mode": mode,
        "session_id": row["session_id"],
        "label": row["label"],
        "pid": row["pid"],
        "round": row["round"],
        "author": row["author"],
        "system": row["system"],
        "strategy": row["strategy"],
        "action": row["action"],
        "params": json.dumps(params, sort_keys=True, ensure_ascii=True),
        "valid_metric": metric(metrics.get("valid"), metric_name),
        "baseline_valid_metric": metric(baseline.get("valid"), metric_name),
        "holdout_metric": metric(holdout, metric_name),
        "baseline_holdout_metric": metric(baseline_holdout, metric_name),
        "gates_ok": all(gate[1] for gate in gates),
        "vetoes": vetoes,
        "judge_choice": judge.get("choice"),
        "pre_decision": row["pre_decision"],
        "decision": row["decision"],
        "good_in_holdout": good_in_holdout(
            row["action"], row["system"], holdout, baseline_holdout
        ),
    }


def mean_or_none(values):
    return statistics.mean(values) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def adoption_statistics(proposals):
    recommended = [
        proposal for proposal in proposals
        if proposal["pre_decision"] == "adopt"
    ]
    good = sum(proposal["good_in_holdout"] for proposal in proposals)
    true = sum(proposal["good_in_holdout"] for proposal in recommended)
    false = len(recommended) - true
    return {
        "recommended": len(recommended),
        "good_tested": good,
        "true_adoptions": true,
        "false_adoptions": false,
        "false_adoption_rate": ratio(false, len(recommended)),
        "precision": ratio(true, len(recommended)),
        "recall": ratio(true, good),
    }


def summarize_mode(sessions, proposals, messages):
    statuses = {}
    summaries = []
    for session in sessions:
        status = session["status"] or "unknown"
        statuses[status] = statuses.get(status, 0) + 1
        summaries.append(decode_json(session["summary"], {}))

    tune = [proposal for proposal in proposals if proposal["action"] == "tune"]
    disable = [
        proposal for proposal in proposals if proposal["action"] == "disable"
    ]
    result = {
        "sessions": len(sessions),
        "sessions_by_status": statuses,
        "proposals_tested": len(proposals),
        "tune_tested": len(tune),
        "disable_tested": len(disable),
        **adoption_statistics(proposals),
        "recommended_disable": sum(
            proposal["pre_decision"] == "adopt" for proposal in disable
        ),
        "gates_ok_rate": ratio(
            sum(proposal["gates_ok"] for proposal in proposals),
            len(proposals),
        ),
        "mean_vetoes": mean_or_none(
            [proposal["vetoes"] for proposal in proposals]
        ),
    }
    result.update(
        {
            f"{name}_tune": value
            for name, value in adoption_statistics(tune).items()
        }
    )

    def summary_values(name):
        return [
            summary[name]
            for summary in summaries
            if summary.get(name) is not None
        ]

    costs = summary_values("cost_usd")
    result["cost_usd_mean"] = mean_or_none(costs)
    result["cost_usd_std"] = (
        statistics.pstdev(costs)
        if len(costs) > 1
        else (0 if costs else None)
    )
    for name in ("tokens_in", "tokens_out", "calls", "rounds"):
        result[f"{name}_mean"] = mean_or_none(summary_values(name))
    result["errors_total"] = sum(summary_values("errors"))
    result["total_cost_usd"] = sum(costs)

    result["tool_calls_total"] = sum(
        message["tool_calls"] or 0 for message in messages
    )
    result["proposal_tokens_in_mean"] = mean_or_none(
        [
            message["tokens_in"]
            for message in messages
            if message["stage"] == "proposal"
            and message["tokens_in"] is not None
        ]
    )
    for system, name in (
        ("range", "holdout_delta_range_usd"),
        ("trend", "holdout_delta_trend_pct"),
    ):
        result[name] = mean_or_none(
            [
                proposal["holdout_metric"] - proposal["baseline_holdout_metric"]
                for proposal in tune
                if proposal["pre_decision"] == "adopt"
                and proposal["system"] == system
            ]
        )
    return result


def read_mode(mode, mock):
    path = database_path(mode, mock)
    if not path.exists():
        return [], [], []

    connection = open_readonly(path)
    try:
        # Use a single read snapshot, even if sessions are being written.
        connection.execute("BEGIN")
        sessions = connection.execute(
            "SELECT * FROM sessions WHERE label GLOB 'abl-*' ORDER BY id"
        ).fetchall()
        proposals = [
            proposal_record(mode, row)
            for row in connection.execute(
                "SELECT p.*, s.label AS label "
                "FROM proposals AS p "
                "JOIN sessions AS s ON s.id=p.session_id "
                "WHERE s.label GLOB 'abl-*' ORDER BY p.id"
            )
        ]
        messages = connection.execute(
            "SELECT m.stage, m.tokens_in, m.tool_calls "
            "FROM messages AS m "
            "JOIN sessions AS s ON s.id=m.session_id "
            "WHERE s.label GLOB 'abl-*' ORDER BY m.id"
        ).fetchall()
        return sessions, proposals, messages
    finally:
        connection.close()


def print_table(modes):
    columns = (
        ("mode", None),
        ("sessions", "sessions"),
        ("tested", "proposals_tested"),
        ("recommended", "recommended"),
        ("true", "true_adoptions"),
        ("false", "false_adoptions"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("cost_usd", "total_cost_usd"),
    )

    def display(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return str(round(value, 2))
        return str(value)

    rows = [[title for title, _ in columns]]
    rows.extend(
        [
            mode if key is None else display(result[key])
            for _, key in columns
        ]
        for mode, result in modes.items()
    )
    widths = [
        max(len(row[index]) for row in rows)
        for index in range(len(columns))
    ]
    for row in rows:
        print(
            "  ".join(
                value.ljust(width)
                for value, width in zip(row, widths)
            ).rstrip()
        )


def analyze_ablation(args):
    modes = {}
    proposal_rows = []
    for mode in MODES:
        sessions, proposals, messages = read_mode(mode, args.mock)
        modes[mode] = summarize_mode(sessions, proposals, messages)
        proposal_rows.extend(proposals)

    results_dir = ROOT / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "modes": modes,
        "definition": DEFINITION,
        "n_sessions_per_mode": {
            mode: result["sessions"] for mode, result in modes.items()
        },
    }
    json_path = results_dir / "ablation.json"
    csv_path = results_dir / "ablation_proposals.csv"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(proposal_rows)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print_table(modes)


def parse_modes(value):
    modes = [mode.strip() for mode in value.split(",")]
    if not modes or any(mode not in MODES for mode in modes):
        raise argparse.ArgumentTypeError(
            "Expected a comma-separated list of: " + ", ".join(MODES)
        )
    return list(dict.fromkeys(modes))


def nonnegative_integer(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.")
    return number


def nonnegative_budget(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative USD cap.") from exc
    if not 0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("Expected a finite nonnegative USD cap.")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run resumable ablation sessions.")
    run_parser.add_argument(
        "--modes",
        type=parse_modes,
        default=",".join(MODES),
        help="Comma-separated modes; defaults to all available modes.",
    )
    run_parser.add_argument(
        "--n", type=nonnegative_integer, default=5,
        help="Sessions per mode.",
    )
    run_parser.add_argument(
        "--max-rounds", type=nonnegative_integer, default=2,
        help="Maximum rounds per session.",
    )
    run_parser.add_argument(
        "--budget", type=nonnegative_budget, default=40,
        help="Invocation USD cap, checked after each successful session.",
    )
    run_parser.add_argument(
        "--mock", action="store_true",
        help="Use mock LLM replies with real offline backtests.",
    )
    run_parser.set_defaults(handler=run_ablation)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Analyze persisted ablation sessions."
    )
    analyze_parser.add_argument(
        "--mock", action="store_true", help="Read mock databases instead."
    )
    analyze_parser.set_defaults(handler=analyze_ablation)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
