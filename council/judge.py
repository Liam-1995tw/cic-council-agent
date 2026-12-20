"""Objective decisions using hard gates and the judge LLM role."""
from __future__ import annotations

import json

from council.llm import LLM
from council.roles import ROLES


def _f(x):
    return float(x) if x is not None else 0.0


def range_gates(
    prop: dict,
    base: dict,
    perturbs: list[dict],
    stress: dict | None,
    action: str,
    g: dict,
) -> list[tuple]:
    tr, va, btr, bva = prop["train"], prop["valid"], base["train"], base["valid"]
    if action == "disable":
        losing = _f(btr["pnl_usd"]) < 0 and _f(bva["pnl_usd"]) < 0
        cr = bva.get("cost_to_stop_pct")
        return [
            (
                "baseline loses in train and valid, or cost/stop > 10%",
                losing or (cr is not None and cr > 10),
                f"train {btr['pnl_usd']} / valid {bva['pnl_usd']} / cost/stop {cr}%",
            )
        ]

    gross = _f(va["pnl_usd"]) + _f(va["fees_usd"])
    fee_share = _f(va["fees_usd"]) / gross if gross > 0 else 1.0
    pp = [p["valid"]["pnl_usd"] > 0 for p in perturbs]
    dd_lim = g["dd_vs_baseline_max"] * max(abs(_f(bva["max_dd_usd"])), 1.0)
    out = [
        ("train PnL > 0", _f(tr["pnl_usd"]) > 0, tr["pnl_usd"]),
        ("valid PnL > 0", _f(va["pnl_usd"]) > 0, va["pnl_usd"]),
        (
            f"valid PF >= {g['valid_pf_min']}",
            _f(va["PF"]) >= g["valid_pf_min"],
            va["PF"],
        ),
        (
            f"train trades >= {g['train_trades_min']}",
            tr["trades"] >= g["train_trades_min"],
            tr["trades"],
        ),
        (
            f"valid trades >= {g['valid_trades_min']}",
            va["trades"] >= g["valid_trades_min"],
            va["trades"],
        ),
        (
            "valid PnL > baseline",
            _f(va["pnl_usd"]) > _f(bva["pnl_usd"]),
            f"{va['pnl_usd']} vs {bva['pnl_usd']}",
        ),
        (
            f"valid drawdown <= baseline x {g['dd_vs_baseline_max']}",
            abs(_f(va["max_dd_usd"])) <= dd_lim,
            va["max_dd_usd"],
        ),
        (
            f"fees <= {int(100 * g['fee_share_max'])}% of gross profit",
            fee_share <= g["fee_share_max"],
            f"{100 * fee_share:.0f}%",
        ),
        (
            "cost <= 10% of stop (median)",
            va.get("cost_to_stop_pct") is not None and va["cost_to_stop_pct"] <= 10,
            va.get("cost_to_stop_pct"),
        ),
    ]
    if perturbs:
        out.append(
            (
                f"+/-10% perturbations positive >= {int(100 * g['perturb_pass_min'])}%",
                sum(pp) / len(pp) >= g["perturb_pass_min"],
                f"{sum(pp)}/{len(pp)}",
            )
        )
    if stress is not None:
        out.append(
            (
                f"valid PnL >= {g['stress_valid_min']} at 2x costs",
                _f(stress["valid"]["pnl_usd"]) >= g["stress_valid_min"],
                stress["valid"]["pnl_usd"],
            )
        )
    return out


def trend_gates(
    prop: dict,
    base: dict,
    perturbs: list[dict],
    stress: dict | None,
    g: dict,
) -> list[tuple]:
    tr, va, bva = prop["train"], prop["valid"], base["valid"]
    avg = lambda s: _f(s.get("avg_ret_pct")) if s.get("trades") else 0.0
    out = [
        (
            f"train average return per trade >= {g['avg_ret_min']}%",
            avg(tr) >= g["avg_ret_min"],
            avg(tr),
        ),
        (
            f"valid average return per trade >= {g['avg_ret_min']}%",
            avg(va) >= g["avg_ret_min"],
            avg(va),
        ),
        (
            f"liquidations <= {g['max_liquidations']}",
            tr.get("liquidations", 0) + va.get("liquidations", 0)
            <= g["max_liquidations"],
            tr.get("liquidations", 0) + va.get("liquidations", 0),
        ),
        (
            "valid average return per trade >= baseline",
            avg(va) >= avg(bva),
            f"{avg(va)} vs {avg(bva)}",
        ),
        (
            "cost <= 10% of stop (median)",
            va.get("cost_to_stop_pct") is not None and va["cost_to_stop_pct"] <= 10,
            va.get("cost_to_stop_pct"),
        ),
    ]
    if perturbs:
        pp = [avg(p["valid"]) >= g["avg_ret_min"] for p in perturbs]
        out.append(
            (
                f"+/-10% perturbations meeting target >= {int(100 * g['perturb_pass_min'])}%",
                sum(pp) / len(pp) >= g["perturb_pass_min"],
                f"{sum(pp)}/{len(pp)}",
            )
        )
    if stress is not None:
        out.append(
            (
                "valid average return per trade > 0 at 2x costs",
                avg(stress["valid"]) > 0,
                avg(stress["valid"]),
            )
        )
    return out


ZERO = {
    "trades": 0,
    "win_rate_pct": 0,
    "pnl_usd": 0,
    "PF": 0,
    "max_dd_usd": 0,
    "fees_usd": 0,
}


def judge_state(
    system: str,
    prop: dict,
    base: dict,
    gates: list[tuple],
    vetoes: int,
    n_tested: int,
    action: str = "tune",
    show_gates: bool = True,
) -> dict:
    keep = (
        "trades",
        "win_rate_pct",
        "pnl_usd",
        "PF",
        "max_dd_usd",
        "avg_ret_pct",
        "liquidations",
        "fees_usd",
        "cost_to_stop_pct",
    )
    pick = lambda s: {k: _f(v) for k, v in s.items() if k in keep}
    if action == "disable":
        # Disabling means the proposal makes no trades and earns no PnL.
        prop = {"train": ZERO, "valid": ZERO}
        cr = base["valid"].get("cost_to_stop_pct")
        extra = {
            "baseline_cost_to_stop_pct": cr,
            "breaks_cost_rule_10pct": bool(cr is not None and cr > 10),
        }
    else:
        extra = {}

    state = {
        "system": system,
        "change": (
            "disable strategy (stop trading it)"
            if action == "disable"
            else "parameter change"
        ),
        "proposal": {"train": pick(prop["train"]), "valid": pick(prop["valid"])},
        "baseline": {"train": pick(base["train"]), "valid": pick(base["valid"])},
        "reviewer_vetoes": vetoes,
        "proposals_tested_this_session": n_tested,
        **extra,
    }
    if show_gates:
        state.update(
            {
                "gates_passed": sum(1 for _, ok, _ in gates if ok),
                "gates_total": len(gates),
                "gates_failed": [name for name, ok, _ in gates if not ok],
            }
        )
    return state


def ask_judge(llm: LLM, provider: str, state: dict) -> dict:
    prompt = "Decide on this proposal. State (numbers only):\n" + json.dumps(state, default=lambda o: bool(o) if type(o).__name__ == "bool_" else (float(o) if hasattr(o, "__float__") else str(o)))
    reply = llm.call(provider, ROLES["judge"].tier, ROLES["judge"].system(), prompt)
    data = reply.data if isinstance(reply.data, dict) else {}
    verdict = data.get("verdict", "reject")
    return {
        "choice": verdict if verdict in ("adopt", "reject", "redebate") else "reject",
        "reason": str(data.get("reason", "")),
        "tokens_in": int(reply.tokens_in),
        "tokens_out": int(reply.tokens_out),
        "cost": float(reply.cost),
        "model": reply.model,
        "error": reply.error,
    }
