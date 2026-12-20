#!/usr/bin/env python3
"""Analyse the original council database without modifying it.

Only non-mock sessions are included. Message rows are counted as calls;
nonempty message errors are counted as errors. Provider costs come from
messages, except judge ("jev") costs, which come from session cost ledgers.
Overall, monthly, and per-session costs use the session cost ledgers.

Exports contain numeric data, timestamps, and ASCII categorical identifiers,
never message text, review reasons, rationales, or other free-text fields.
Calendar coverage is the inclusive span between the first and last session
dates. Proposals without gates do not count as having passed all gates.
"""

import argparse
import collections
import json
from pathlib import Path
import sqlite3
import statistics


STRATEGY = {
    "S1_ATR\u5747\u503c\u56de\u6b78": "S1_atr_reversion",
    "S2_\u6a1e\u8ef8\u9edePivot": "S2_pivot",
    "S3_\u7d71\u8a08\u5206\u4f4d\u6578": "S3_quantile",
    "S4_\u8da8\u52e2\u904e\u6ffe\u56de\u6b78": "S4_trend_filtered_reversion",
    "S5_\u5340\u9593\u7a81\u7834": "S5_range_breakout",
    "R1_30\u65e5\u5340\u9593\u6ce2\u6bb5": "R1_range_swing",
    "R2_\u76e4\u4e2d\u53cd\u8f49\u78ba\u8a8d": "R2_intraday_reversal",
    "R3_30\u65e5\u652f\u6490\u58d3\u529b": "R3_support_resistance",
    "B1_\u5927\u7d04\u7bc4\u570d": "B1_approx_range",
    "B2_\u7bc4\u570d\u52a0\u505c\u6a5f": "B2_range_with_halts",
    "S1\u512a\u5316_ATR\u56de\u6b78": "S1opt_atr_reversion",
    "S2\u512a\u5316_Pivot\u9031\u672b": "S2opt_pivot_weekend",
    "S3\u512a\u5316_\u5206\u4f4d\u6578": "S3opt_quantile",
    "S4\u512a\u5316_\u8da8\u52e2\u56de\u6b78": "S4opt_trend_reversion",
    "S5\u512a\u5316_\u8da8\u52e2\u7a81\u7834": "S5opt_trend_breakout",
    "R3\u512a\u5316_\u652f\u6490\u58d3\u529b": "R3opt_support_resistance",
    "C1_\u98a8\u63a7\u7d44\u5408": "C1_risk_combo",
    "A1_\u81ea\u9069\u61c930\u65e5": "A1_adaptive",
    "CIC": "TREND",
}

METRIC = {
    "\u7b46\u6578": "trades",
    "\u52dd\u7387%": "win_rate_pct",
    "\u7e3d\u640d\u76ca$": "pnl_usd",
    "PF": "PF",
    "\u6700\u5927\u56de\u64a4$": "max_dd_usd",
    "\u624b\u7e8c\u8cbb$": "fees_usd",
    "\u6210\u672c/\u6b62\u640d%": "cost_to_stop_pct",
    "\u5e73\u5747\u6bcf\u7b46%": "avg_ret_pct",
    "\u7206\u5009\u7b46\u6578": "liquidations",
    "\u671f\u671b\u503c$": "expectancy_usd",
    "\u6700\u5927\u9023\u8667": "max_consec_losses",
    "\u4e2d\u4f4d\u6578%": "median_ret_pct",
    "≥25%\u5360\u6bd4%": "share_ge25_pct",
    "\u6700\u5dee%": "worst_pct",
    "\u6700\u4f73%": "best_pct",
    "\u6b62\u640d\u8ddd\u96e2%\u4e2d\u4f4d\u6578": "median_stop_pct",
}

ROOT = Path(__file__).resolve().parents[1]
DROP = object()


def reject_json_constant(value):
    raise ValueError("Non-finite numeric constant in database JSON")


def decode_json(value, default):
    if value is None or value == "":
        return default
    return json.loads(value, parse_constant=reject_json_constant)


def json_object(value):
    decoded = decode_json(value, {})
    return decoded if isinstance(decoded, dict) else {}


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def number(value):
    if value is None:
        return 0
    if not is_number(value):
        raise ValueError("Expected a finite numeric database value")
    return value


def identifier(value, default="unknown"):
    """Accept ASCII machine identifiers, not arbitrary text."""
    if not isinstance(value, str) or not value or not value.isascii():
        return default
    if not all(character.isalnum() or character in "_-.:/" for character in value):
        return default
    return value


def scalar_identifier(value):
    if is_number(value):
        return value
    return identifier(value, None)


def timestamp(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid session timestamp")
    if not all(character in "0123456789- :" for character in value):
        raise ValueError("Invalid session timestamp")
    return value


def numeric_list_value(value):
    """Retain finite numbers and lists containing only numeric/list values."""
    if is_number(value):
        return value
    if isinstance(value, list):
        result = []
        for item in value:
            cleaned = numeric_list_value(item)
            if cleaned is DROP:
                return DROP
            result.append(cleaned)
        return result
    return DROP


def sanitize_params(value):
    result = {}
    for key, item in json_object(value).items():
        clean_key = identifier(key, None)
        clean_value = numeric_list_value(item)
        if clean_key is not None and clean_value is not DROP:
            result[clean_key] = clean_value
    return result


def translate_metrics(value):
    if not isinstance(value, dict):
        return {}
    return {
        METRIC[key]: item
        for key, item in value.items()
        if key in METRIC and is_number(item)
    }


def validation_metrics(value):
    decoded = json_object(value)
    return translate_metrics(decoded.get("valid", {}))


def baseline_validation_metrics(value):
    decoded = json_object(value)
    # Some historical baseline records store validation metrics directly.
    return translate_metrics(decoded.get("valid", decoded))


def sanitize_costs(value):
    result = collections.Counter()
    for provider, cost in json_object(value).items():
        result[identifier(provider)] += number(cost)
    return dict(sorted(result.items()))


def error_class(error):
    lowered = error.lower()
    if "401" in lowered or "authentication" in lowered:
        return "authentication"
    if "quota" in lowered or "429" in lowered or "rate" in lowered:
        return "quota"
    if "connection" in lowered or "timeout" in lowered:
        return "connection"
    return "other"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def provider_stats():
    return {
        "calls": 0,
        "errors": 0,
        "cost_usd": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }


def role_stats():
    return {"calls": 0, "errors": 0, "providers": set()}


def review_stats():
    return {
        "reviews": 0,
        "vetoes": 0,
        "failed_call_pass": 0,
        "no_reply_pass": 0,
    }


def monthly_stats():
    return {
        "sessions": 0,
        "done": 0,
        "calls": 0,
        "errors": 0,
        "cost_usd": 0,
    }


def describe(values):
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def read_database(path):
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("BEGIN")
        sessions = connection.execute(
            """
            SELECT id, started, ended, status, round, costs
            FROM sessions
            WHERE mock = 0
            ORDER BY started, id
            """
        ).fetchall()

        messages = connection.execute(
            """
            SELECT m.session_id, m.provider, m.role, m.error,
                   m.cost, m.tokens_in, m.tokens_out
            FROM messages AS m
            JOIN sessions AS s ON s.id = m.session_id
            WHERE s.mock = 0
            ORDER BY m.session_id, m.id
            """
        ).fetchall()

        proposals = connection.execute(
            """
            SELECT p.session_id, p.pid, p.round, p.author, p.system,
                   p.strategy, p.action, p.params, p.metrics, p.baseline,
                   p.gates, p.reviews, p.jev, p.decision
            FROM proposals AS p
            JOIN sessions AS s ON s.id = p.session_id
            WHERE s.mock = 0
            ORDER BY p.session_id, p.id
            """
        ).fetchall()

        coverage = connection.execute(
            """
            SELECT MIN(date(started)) AS first,
                   MAX(date(started)) AS last,
                   CAST(
                       julianday(MAX(date(started)))
                       - julianday(MIN(date(started)))
                       AS INTEGER
                   ) + 1 AS days,
                   COUNT(*) - COUNT(date(started)) AS invalid_dates
            FROM sessions
            WHERE mock = 0
            """
        ).fetchone()
        if coverage["invalid_dates"]:
            raise ValueError("A real session has an invalid start date")
        return sessions, messages, proposals, dict(coverage)
    finally:
        connection.close()


def analyse(sessions, messages, proposals, coverage):
    sanitized = []
    session_index = {}
    by_provider = collections.defaultdict(provider_stats)
    by_role = collections.defaultdict(role_stats)
    error_types = collections.defaultdict(collections.Counter)
    by_status = collections.Counter()
    monthly = collections.defaultdict(monthly_stats)
    reviews = collections.defaultdict(review_stats)
    by_system_action = collections.defaultdict(collections.Counter)
    by_decision = collections.Counter()
    by_system_action_decision = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    gates_by_action = collections.Counter()
    proposals_by_action = collections.Counter()
    all_gates_passed = 0
    unreviewed_adoptions = 0

    for row in sessions:
        session = {
            "id": number(row["id"]),
            "started": timestamp(row["started"]),
            "ended": timestamp(row["ended"]),
            "status": identifier(row["status"]),
            "rounds": number(row["round"]),
            "costs": sanitize_costs(row["costs"]),
            "calls": 0,
            "errors": 0,
            "calls_by_provider": collections.Counter(),
            "errors_by_provider": collections.Counter(),
            "tokens_in": 0,
            "tokens_out": 0,
            "proposals": [],
        }
        sanitized.append(session)
        session_index[row["id"]] = session
        by_status[session["status"]] += 1

        for provider in session["costs"]:
            by_provider[provider]
        by_provider["jev"]["cost_usd"] += session["costs"].get("jev", 0)

    for row in messages:
        session = session_index[row["session_id"]]
        provider = identifier(row["provider"])
        role = identifier(row["role"])
        error = row["error"]
        has_error = bool(error and str(error).strip())
        tokens_in = number(row["tokens_in"])
        tokens_out = number(row["tokens_out"])

        session["calls"] += 1
        session["errors"] += int(has_error)
        session["calls_by_provider"][provider] += 1
        session["errors_by_provider"][provider] += int(has_error)
        session["tokens_in"] += tokens_in
        session["tokens_out"] += tokens_out

        provider_record = by_provider[provider]
        provider_record["calls"] += 1
        provider_record["errors"] += int(has_error)
        provider_record["tokens_in"] += tokens_in
        provider_record["tokens_out"] += tokens_out
        if provider != "jev":
            provider_record["cost_usd"] += number(row["cost"])

        role_record = by_role[role]
        role_record["calls"] += 1
        role_record["errors"] += int(has_error)
        role_record["providers"].add(provider)

        if has_error:
            error_types[provider][error_class(str(error))] += 1

    for row in proposals:
        system = identifier(row["system"])
        if system == "cic":
            system = "trend"
        action = identifier(row["action"])
        decision = identifier(row["decision"])

        gates = decode_json(row["gates"], [])
        if not isinstance(gates, list):
            gates = []
        gates_passed = sum(
            1
            for gate in gates
            if isinstance(gate, list)
            and len(gate) >= 2
            and (
                gate[1] is True
                or (is_number(gate[1]) and gate[1] == 1)
            )
        )
        passed_all = bool(gates) and gates_passed == len(gates)
        all_gates_passed += int(passed_all)
        gates_by_action[action] += int(passed_all)
        proposals_by_action[action] += 1

        vetoes = []
        failed_review_calls = 0
        for raw_role, review in json_object(row["reviews"]).items():
            if not isinstance(review, dict):
                continue
            role = identifier(raw_role)
            record = reviews[role]
            record["reviews"] += 1
            verdict = review.get("verdict")
            reason = review.get("reason")
            if not isinstance(reason, str):
                reason = ""

            if verdict == "veto":
                record["vetoes"] += 1
                vetoes.append(role)
            elif verdict == "pass":
                failed_call = "\u547c\u53eb\u5931\u6557" in reason
                no_reply = "\u672a\u56de\u8986" in reason
                record["failed_call_pass"] += int(failed_call)
                record["no_reply_pass"] += int(no_reply)
                failed_review_calls += int(failed_call)

        if decision == "adopt" and failed_review_calls >= 2:
            unreviewed_adoptions += 1

        proposal = {
            "pid": scalar_identifier(row["pid"]),
            "round": number(row["round"]),
            "author": identifier(row["author"]),
            "system": system,
            "strategy": STRATEGY.get(row["strategy"], "OTHER"),
            "action": action,
            "params": sanitize_params(row["params"]),
            "valid": validation_metrics(row["metrics"]),
            "baseline_valid": baseline_validation_metrics(row["baseline"]),
            "gates_passed": gates_passed,
            "gates_total": len(gates),
            "vetoes": sorted(vetoes),
            "failed_review_calls": failed_review_calls,
            "judge": scalar_identifier(json_object(row["jev"]).get("choice")),
            "decision": decision,
        }
        session_index[row["session_id"]]["proposals"].append(proposal)
        by_system_action[system][action] += 1
        by_decision[decision] += 1
        by_system_action_decision[system][action][decision] += 1

    per_session = []
    done_costs = []
    openai_done_costs = []
    total_cost = 0
    total_calls = 0
    total_errors = 0
    total_tokens_in = 0
    total_tokens_out = 0

    for session in sanitized:
        session["calls_by_provider"] = dict(
            sorted(session["calls_by_provider"].items())
        )
        session["errors_by_provider"] = dict(
            sorted(session["errors_by_provider"].items())
        )
        date = session["started"].split(" ", 1)[0]
        month = date.rsplit("-", 1)[0]
        cost = sum(session["costs"].values())
        done = session["status"] == "done"
        adopted = sum(
            proposal["decision"] == "adopt"
            for proposal in session["proposals"]
        )

        per_session.append(
            {
                "id": session["id"],
                "date": date,
                "status": session["status"],
                "rounds": session["rounds"],
                "proposals": len(session["proposals"]),
                "adopted": adopted,
                "cost_usd": cost,
                "calls": session["calls"],
                "errors": session["errors"],
                "error_rate": ratio(session["errors"], session["calls"]),
            }
        )

        month_record = monthly[month]
        month_record["sessions"] += 1
        month_record["done"] += int(done)
        month_record["calls"] += session["calls"]
        month_record["errors"] += session["errors"]
        month_record["cost_usd"] += cost

        if done:
            done_costs.append(cost)
            openai_done_costs.append(session["costs"].get("openai", 0))

        total_cost += cost
        total_calls += session["calls"]
        total_errors += session["errors"]
        total_tokens_in += session["tokens_in"]
        total_tokens_out += session["tokens_out"]

    for record in by_provider.values():
        record["error_rate"] = ratio(record["errors"], record["calls"])

    for record in by_role.values():
        providers = sorted(record.pop("providers"))
        # Preserve substitutions rather than attributing every call to one vendor.
        record["provider"] = providers[0] if len(providers) == 1 else providers
        record["error_rate"] = ratio(record["errors"], record["calls"])

    for record in reviews.values():
        record["veto_rate"] = ratio(record["vetoes"], record["reviews"])

    for record in monthly.values():
        record["error_rate"] = ratio(record["errors"], record["calls"])

    result = {
        "period": {
            "first": coverage["first"],
            "last": coverage["last"],
        },
        "sessions": {
            "total": len(sanitized),
            "by_status": dict(sorted(by_status.items())),
        },
        "calendar_days_covered": coverage["days"] or 0,
        "by_provider": dict(sorted(by_provider.items())),
        "total_cost_usd": total_cost,
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "total_calls": total_calls,
        "total_errors": total_errors,
        "by_role": dict(sorted(by_role.items())),
        "error_types": {
            provider: {
                category: error_types[provider].get(category, 0)
                for category in (
                    "authentication",
                    "quota",
                    "connection",
                    "other",
                )
            }
            for provider in sorted(by_provider)
        },
        "proposals": {
            "total": len(proposals),
            "by_system_action": {
                system: dict(sorted(actions.items()))
                for system, actions in sorted(by_system_action.items())
            },
            "by_decision": dict(sorted(by_decision.items())),
            "by_system_action_decision": {
                system: {
                    action: dict(sorted(decisions.items()))
                    for action, decisions in sorted(actions.items())
                }
                for system, actions in sorted(by_system_action_decision.items())
            },
        },
        "gates": {
            "overall": ratio(all_gates_passed, len(proposals)),
            "by_action": {
                action: ratio(gates_by_action[action], count)
                for action, count in sorted(proposals_by_action.items())
            },
        },
        "reviews": dict(sorted(reviews.items())),
        "unreviewed_adoptions": unreviewed_adoptions,
        "per_session": per_session,
        "cost_per_done_session": describe(done_costs),
        "openai_only_cost_per_done_session": {
            "mean": (
                statistics.mean(openai_done_costs)
                if openai_done_costs
                else None
            ),
        },
        "monthly": dict(sorted(monthly.items())),
    }
    return sanitized, result


def assert_ascii(value):
    """Check actual strings, rather than merely escaping non-ASCII characters."""
    if isinstance(value, str):
        if not value.isascii():
            raise ValueError("Non-ASCII content in sanitized output")
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_ascii(key)
            assert_ascii(item)
    elif isinstance(value, list):
        for item in value:
            assert_ascii(item)


def export(sessions, result):
    assert_ascii(sessions)
    assert_ascii(result)

    # Serialize before opening either destination, catching invalid values first.
    session_lines = [
        json.dumps(session, ensure_ascii=True, allow_nan=False, sort_keys=True)
        for session in sessions
    ]
    result_text = json.dumps(
        result,
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )

    data_directory = ROOT / "data"
    results_directory = data_directory / "results"
    results_directory.mkdir(parents=True, exist_ok=True)

    with (data_directory / "sessions_sanitized.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for line in session_lines:
            output.write(line + "\n")

    with (results_directory / "retrospective.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        output.write(result_text + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        required=True,
        metavar="PATH",
        help="Path to the original council.db; opened read-only.",
    )
    args = parser.parse_args()

    try:
        rows = read_database(args.db)
        sessions, result = analyse(*rows)
        export(sessions, result)
    except (sqlite3.Error, OSError, ValueError) as error:
        parser.error(str(error))

    top_level_numbers = {
        "sessions": result["sessions"]["total"],
        "calendar_days_covered": result["calendar_days_covered"],
        "proposals": result["proposals"]["total"],
        "total_cost_usd": result["total_cost_usd"],
        "total_tokens_in": result["total_tokens_in"],
        "total_tokens_out": result["total_tokens_out"],
        "total_calls": result["total_calls"],
        "total_errors": result["total_errors"],
        "unreviewed_adoptions": result["unreviewed_adoptions"],
    }
    print(json.dumps(top_level_numbers, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
