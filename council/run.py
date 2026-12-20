"""Orchestrate an offline, recommendation-only LLM investment committee.

Usage: python -m council.run [--mock] [--mode MODE] [--max-rounds N]
Results are stored in data/runs/council.db and reports/council.
No configuration is changed and no order is placed.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from council import agent
from council import evaluate as ev
from council import facts as F
from council import judge
from council.llm import LLM, Reply, scrub
from council.roles import REVIEWERS, ROLES

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "runs" / "council.db"
REPORTS = ROOT / "reports" / "council"
UTC = timezone.utc
MODES = ("single", "llm_review", "full", "full_tools")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started TEXT, ended TEXT, status TEXT, round INTEGER, speaker TEXT,
    costs TEXT, summary TEXT, mock INTEGER, mode TEXT, label TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER, ts TEXT, round INTEGER, stage TEXT, role TEXT,
    title TEXT, provider TEXT, model TEXT, substitute TEXT, text TEXT,
    data TEXT, cost REAL, tokens_in INTEGER, tokens_out INTEGER,
    citations TEXT, error TEXT, tool_calls INTEGER
);
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER, pid TEXT, round INTEGER, author TEXT, system TEXT,
    strategy TEXT, action TEXT, params TEXT, rationale TEXT, metrics TEXT,
    baseline TEXT, robustness TEXT, gates TEXT, reviews TEXT, judge TEXT,
    holdout TEXT, baseline_holdout TEXT, pre_decision TEXT, decision TEXT
);
"""


def jdump(value) -> str:
    def convert(item):
        if isinstance(item, type):
            return item.__name__
        if type(item).__name__ == "bool_":
            return bool(item)
        return float(item) if hasattr(item, "__float__") else str(item)

    return json.dumps(value, ensure_ascii=True, default=convert)


def now_utc() -> datetime:
    return datetime.now(UTC)


def visible(value):
    """Remove held-out segments recursively before constructing agent inputs."""
    if isinstance(value, dict):
        return {
            key: visible(item)
            for key, item in value.items()
            if key not in ("holdout", "baseline_holdout")
        }
    if isinstance(value, (list, tuple)):
        return [visible(item) for item in value]
    return value


def prompt_json(value) -> str:
    return jdump(visible(value))


def train_valid(metrics: dict) -> dict:
    return visible({segment: metrics[segment] for segment in ("train", "valid")})


class Council:
    def __init__(
        self, mode=None, mock=False, max_rounds=None, db_path=None, label=""
    ):
        self.cfg = yaml.safe_load(
            (HERE / "council.yaml").read_text(encoding="utf-8")
        )
        if mode is not None:
            self.cfg["mode"] = mode
        self.mode = self.cfg["mode"]
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if max_rounds is not None:
            self.cfg["max_rounds"] = max_rounds

        self.mock = mock
        self.label = label
        self.round = 0
        self.over_budget = False
        self.history: list[dict] = []
        self.tested: set[str] = set()
        self.range_ev = None
        self.trend_ev = None
        self._baselines: dict[tuple[str, str], dict] = {}
        self.facts: dict = {}
        self.agenda: list = []
        self.costs = {"openai": 0.0, "claude": 0.0, "perplexity": 0.0}
        self.llm = LLM(self.cfg, mock=mock, mock_fn=self._mock_reply)

        self.db_path = Path(db_path) if db_path is not None else DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.executescript(SCHEMA)
        cur = self.con.execute(
            """INSERT INTO sessions
               (started, status, round, speaker, costs, mock, mode, label)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                now_utc().strftime("%Y-%m-%d %H:%M:%S"),
                "running",
                self.round,
                "",
                jdump(self.costs),
                int(mock),
                self.mode,
                self.label,
            ),
        )
        self.sid = cur.lastrowid
        self.con.commit()

    # ---------- Status and messages ----------
    def status(self, **values):
        allowed = {
            "started", "ended", "status", "round", "speaker", "costs",
            "summary", "mock", "mode", "label",
        }
        if not values.keys() <= allowed:
            raise ValueError("Unknown session status field")
        values.setdefault("costs", jdump(self.costs))
        assignments = ", ".join(f"{key}=?" for key in values)
        self.con.execute(
            f"UPDATE sessions SET {assignments} WHERE id=?",
            (*values.values(), self.sid),
        )
        self.con.commit()

    def provider_of(self, role_id: str) -> str:
        return self.cfg.get("providers", {}).get(role_id, "openai")

    def log(self, stage: str, role: str, reply: Reply):
        self.costs[reply.provider] = (
            self.costs.get(reply.provider, 0.0) + reply.cost
        )
        if sum(self.costs.values()) > self.cfg["session_budget_usd"]:
            self.over_budget = True
        error = scrub(reply.error) if reply.error else ""
        self.con.execute(
            """INSERT INTO messages
               (session_id, ts, round, stage, role, title, provider, model,
                substitute, text, data, cost, tokens_in, tokens_out,
                citations, error, tool_calls)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                self.sid,
                now_utc().strftime("%Y-%m-%d %H:%M:%S"),
                self.round,
                stage,
                role,
                ROLES[role].title,
                reply.provider,
                reply.model,
                reply.substitute,
                reply.text,
                jdump(reply.data) if reply.data is not None else None,
                reply.cost,
                reply.tokens_in,
                reply.tokens_out,
                jdump(reply.citations),
                error,
                reply.tool_calls,
            ),
        )
        self.status()
        substitute = (
            f"; substitute for {reply.substitute}" if reply.substitute else ""
        )
        print(
            f"  [{stage}] {ROLES[role].title} "
            f"({reply.model}{substitute}) ${reply.cost:.3f}"
            f"{' ERROR: ' + error if error else ''}",
            flush=True,
        )

    def say(self, stage: str, role: str, prompt: str) -> Reply:
        return self.say_many(stage, [(role, prompt)])[0]

    def say_many(self, stage: str, items: list[tuple[str, str]]) -> list[Reply]:
        """Call roles concurrently; write SQLite messages on the main thread."""
        if not items:
            return []
        self.status(speaker=",".join(role_id for role_id, _ in items))
        agenda_max = self.cfg["agenda_max"]

        def one(item):
            role_id, prompt = item
            provider = self.cfg.get("providers", {}).get(role_id, "openai")
            return self.llm.call(
                provider,
                ROLES[role_id].tier,
                ROLES[role_id].system().replace(
                    "{agenda_max}", str(agenda_max)
                ),
                prompt,
            )

        with ThreadPoolExecutor(max_workers=len(items)) as executor:
            replies = list(executor.map(one, items))
        for (role_id, _), reply in zip(items, replies):
            self.log(stage, role_id, reply)
        return replies

    # ---------- Backtests ----------
    def eval_range(self, items):
        if self.range_ev is None:
            self.range_ev = ev.RangeEvaluator()
        return self.range_ev.run(items)

    def _trend(self):
        if self.trend_ev is None:
            self.trend_ev = ev.TrendEvaluator()
        return self.trend_ev

    def baseline(self, system, strategy):
        if system not in ("range", "trend"):
            raise ValueError(f"Unknown system: {system}")
        if system == "trend":
            strategy = "TREND"
        key = (system, strategy)
        if key not in self._baselines:
            self._baselines[key] = (
                self.eval_range([(strategy, {}, 1)])[0]
                if system == "range"
                else self._trend().run([({}, 1)])[0]
            )
        return self._baselines[key]

    def evaluate(self, p: dict, robustness=True) -> dict:
        """Run base gates, then optional perturbation and doubled-cost checks."""
        system = p["system"]
        strategy = p["strategy"]
        action = p["action"]
        params = p["params"]
        if action not in ("tune", "disable"):
            raise ValueError(f"Unknown action: {action}")
        if system == "trend" and action == "disable":
            raise ValueError("Trend proposals cannot disable the system")

        base = self.baseline(system, strategy)
        settings = self.cfg["gates"][system]
        if action == "disable":
            gates = judge.range_gates(
                base, base, [], None, action, settings
            )
            return {
                "metrics": base,
                "baseline": base,
                "robustness": {},
                "gates": gates,
            }

        robust = {}
        if system == "range":
            metrics = self.eval_range([(strategy, params, 1)])[0]
            gates = judge.range_gates(
                metrics, base, [], None, action, settings
            )
            if robustness and all(ok for _, ok, _ in gates):
                points = ev.perturb(params)
                results = self.eval_range(
                    [(strategy, point, 1) for point in points]
                    + [(strategy, params, 2)]
                )
                perturbations, stress = results[:-1], results[-1]
                robust = {
                    "perturb": [
                        {
                            "params": point,
                            "valid_pnl_usd": result["valid"]["pnl_usd"],
                        }
                        for point, result in zip(points, perturbations)
                    ],
                    "stress_valid_pnl_usd": stress["valid"]["pnl_usd"],
                }
                gates = judge.range_gates(
                    metrics, base, perturbations, stress, action, settings
                )
        else:
            evaluator = self._trend()
            metrics = evaluator.run([(params, 1)])[0]
            gates = judge.trend_gates(metrics, base, [], None, settings)
            if robustness and all(ok for _, ok, _ in gates):
                points = ev.perturb(params)
                perturbations = evaluator.run(
                    [(point, 1) for point in points]
                )
                stress = evaluator.run([(params, 2)])[0]
                robust = {
                    "perturb": [
                        {
                            "params": point,
                            "valid_avg_ret_pct": result["valid"].get(
                                "avg_ret_pct"
                            ),
                        }
                        for point, result in zip(points, perturbations)
                    ],
                    "stress_valid_avg_ret_pct": stress["valid"].get(
                        "avg_ret_pct"
                    ),
                }
                gates = judge.trend_gates(
                    metrics, base, perturbations, stress, settings
                )
        return {
            "metrics": metrics,
            "baseline": base,
            "robustness": robust,
            "gates": gates,
        }

    # ---------- Main flow ----------
    def run(self) -> dict:
        started = now_utc()
        print(
            f"Council session {self.sid}: mode={self.mode}"
            f"{' (mock)' if self.mock else ''}",
            flush=True,
        )
        self.facts = F.build()
        facts = visible(self.facts)
        tunable = ev.range_tunable()
        whitelist_text = prompt_json(ev.whitelist())

        if self.mode != "single":
            data_reply = self.say(
                "briefing",
                "data_engineer",
                "Data quality report:\n" + prompt_json(facts["data_quality"]),
            )
            if isinstance(data_reply.data, dict) and (
                data_reply.data.get("ok") is False
            ):
                return self.finish(
                    "halted",
                    {"halt_reason": data_reply.data.get("halt_reason", "")},
                    facts,
                )

        print("  Computing baseline backtests...", flush=True)
        range_rows = self.eval_range(
            [(strategy, {}, 1) for strategy in tunable]
        )
        for strategy, result in zip(tunable, range_rows):
            self._baselines[("range", strategy)] = result
        trend_base = self.baseline("trend", "TREND")
        baselines = {
            "range": {
                strategy: train_valid(result)
                for strategy, result in zip(tunable, range_rows)
            },
            "trend": train_valid(trend_base),
        }
        current_params = {
            "range": {
                strategy: ev.range_cfg()["strategies"][strategy]
                for strategy in tunable
            },
            "trend": self._trend().cfg["strategy"],
        }

        briefing = {}
        if self.mode != "single":
            attribution, strategist = self.say_many(
                "briefing",
                [
                    (
                        "attribution",
                        f"Forward results by strategy:\n"
                        f"{prompt_json(facts['forward'])}\n"
                        f"Full-year backtest summary:\n"
                        f"{prompt_json(facts['backtest_full_year'])}\n"
                        f"Baseline backtests (train/valid):\n"
                        f"{prompt_json(baselines)}",
                    ),
                    (
                        "strategist",
                        f"Market regime numbers:\n"
                        f"{prompt_json(facts['regime'])}\n"
                        f"Today's date (UTC): {started.date()}",
                    ),
                ],
            )
            briefing = {
                "attribution": attribution.data or attribution.text[:3000],
                "strategist": strategist.data or strategist.text[:3000],
            }
            cio = self.say(
                "agenda",
                "cio",
                f"Output the agenda-step JSON.\n"
                f"Briefing:\n{prompt_json(briefing)}\n"
                f"Forward results:\n{prompt_json(facts['forward'])}\n"
                f"Trend state:\n{prompt_json(facts['trend'])}\n"
                f"Tunable range strategies: {', '.join(tunable)}.\n"
                f"For trend, use strategy=TREND.",
            )
            self.agenda = (
                (cio.data or {}).get("agenda")
                or [{"system": "trend", "strategy": "TREND", "why": "Default"}]
                + [
                    {
                        "system": "range",
                        "strategy": row["strategy"],
                        "why": "Review forward performance",
                    }
                    for row in facts["forward"][:2]
                    if row.get("strategy") in tunable
                ]
            )
            self.agenda = self.agenda[:self.cfg["agenda_max"]]

        no_new = 0
        adopted_round = None
        while self.round < self.cfg["max_rounds"]:
            if self.over_budget:
                return self.finish("budget", {}, facts, self.agenda)
            self.round += 1
            self.status(round=self.round)
            print(f"-- Round {self.round}", flush=True)
            n = self.cfg["proposals_per_researcher"]

            if self.mode == "single":
                # Avoid decision-step identifiers in the proposal-step input.
                history = [
                    {
                        "proposal_id": item["pid"],
                        **{key: value for key, value in item.items()
                           if key != "pid"},
                    }
                    for item in self.history[-30:]
                ]
                solo = self.say(
                    "solo",
                    "solo",
                    f"Proposal step: propose up to {2 * n} proposals across "
                    f"both systems. Use the proposal-step JSON format.\n"
                    f"Facts:\n{prompt_json({key: facts[key] for key in ('forward', 'regime', 'trend')})}\n"
                    f"Current parameters:\n{prompt_json(current_params)}\n"
                    f"Parameter whitelist:\n{whitelist_text}\n"
                    f"Baselines (train/valid):\n{prompt_json(baselines)}\n"
                    f"Previously tested proposals; do not repeat:\n"
                    f"{prompt_json(history)}",
                )
                final = self.collect(solo, "solo", None)
            else:
                context = (
                    f"Agenda:\n{prompt_json(self.agenda)}\n"
                    f"Briefing:\n{prompt_json(briefing)}\n"
                    f"Current parameters:\n{prompt_json(current_params)}\n"
                    f"Parameter whitelist:\n{whitelist_text}\n"
                    f"Baseline backtests (train/valid):\n"
                    f"{prompt_json(baselines)}\n"
                    f"Previously tested proposals; do not repeat:\n"
                    f"{prompt_json(self.history[-30:])}"
                )
                items = [
                    (
                        "researcher_trend",
                        f"{context}\nPropose up to {n} trend proposals "
                        f"(system=trend, strategy=TREND).",
                    ),
                    (
                        "researcher_range",
                        f"{context}\nPropose up to {n} range proposals "
                        f"(system=range), prioritizing the agenda.",
                    ),
                ]
                if self.mode == "full_tools":
                    self.status(
                        speaker=",".join(role_id for role_id, _ in items)
                    )
                    replies = []
                    for role_id, prompt in items:
                        role = ROLES[role_id]
                        replies.append(
                            agent.run_tool_agent(
                                self.llm,
                                self.llm.model_for("openai", role.tier),
                                role.system().replace(
                                    "{agenda_max}",
                                    str(self.cfg["agenda_max"]),
                                ),
                                prompt,
                                agent.Toolbox(self),
                                self.cfg["tool_agent_max_calls"],
                            )
                        )
                    for (role_id, _), reply in zip(items, replies):
                        self.log("proposal", role_id, reply)
                else:
                    replies = self.say_many("proposal", items)

                props = (
                    self.collect(replies[0], "researcher_trend", "trend")
                    + self.collect(replies[1], "researcher_range", "range")
                )
                final = []
                if props:
                    evidence = self.say(
                        "cross_exam",
                        "research_analyst",
                        "Find supporting and opposing evidence for these "
                        f"proposals:\n{prompt_json(props)}",
                    )
                    revisions = self.say_many(
                        "cross_exam",
                        [
                            (
                                role_id,
                                f"{context}\nAll proposals this round:\n"
                                f"{prompt_json(props)}\nExternal evidence:\n"
                                f"{prompt_json(evidence.data or evidence.text[:3000])}\n"
                                f"Comment on the other researcher's proposals "
                                f"in comments. Output your revised final "
                                f"{system} proposals; withdrawals are allowed.",
                            )
                            for role_id, system in (
                                ("researcher_trend", "trend"),
                                ("researcher_range", "range"),
                            )
                        ],
                    )
                    final = (
                        self.collect(
                            revisions[0], "researcher_trend", "trend"
                        )
                        + self.collect(
                            revisions[1], "researcher_range", "range"
                        )
                    )
                    final = final or props
                    pm, quant_dev = self.say_many(
                        "deliberation",
                        [
                            (
                                "pm",
                                f"Rank these proposals:\n{prompt_json(final)}\n"
                                f"Trend state:\n{prompt_json(facts['trend'])}",
                            ),
                            (
                                "quant_dev",
                                f"Normalize these proposals to whitelisted "
                                f"parameters:\n{prompt_json(final)}\n"
                                f"Whitelist:\n{whitelist_text}",
                            ),
                        ],
                    )
                    final = self.normalize(final, quant_dev.data)
                    ranking = {
                        row["pid"]: index
                        for index, row in enumerate(
                            (pm.data or {}).get("ranking") or []
                        )
                        if isinstance(row, dict) and "pid" in row
                    }
                    final.sort(
                        key=lambda proposal: ranking.get(
                            proposal["pid"], len(ranking)
                        )
                    )

            tested = self._test_proposals(final)
            if not tested:
                no_new += 1
                if no_new >= self.cfg["no_new_rounds_stop"]:
                    break
                continue
            no_new = 0

            if self.mode == "single":
                decision_reply = self.say(
                    "solo",
                    "solo",
                    "Decision step: decide adopt or reject for every proposal "
                    "in the table. Use the decision-step JSON format. "
                    "A missing decision counts as reject.\n"
                    + prompt_json(self._review_table(tested, False)),
                )
                decisions = {
                    row.get("pid"): row
                    for row in (decision_reply.data or {}).get("decisions") or []
                    if isinstance(row, dict)
                }
                for p in tested:
                    own = decisions.get(p["pid"], {})
                    p["pre_decision"] = (
                        "adopt" if own.get("decision") == "adopt" else "reject"
                    )
                    p["reviews"] = {}
                    p["judge"] = {}
                    self._complete_proposal(p)
            else:
                show_gates = self.mode in ("full", "full_tools")
                table = self._review_table(tested, show_gates)
                extra = {
                    "cro": (
                        "\nStrategist event risks:\n"
                        + prompt_json(briefing["strategist"])
                    ),
                    "validator": (
                        f"\nProposals tested this session: {len(self.tested)}"
                    ),
                }
                reviews = self.say_many(
                    "review",
                    [
                        (
                            role_id,
                            "Review these proposals. Backtest numbers were "
                            f"computed by code:\n{prompt_json(table)}"
                            f"{extra.get(role_id, '')}",
                        )
                        for role_id in REVIEWERS
                    ],
                )
                for p in tested:
                    p["reviews"] = {
                        role_id: self.review_of(reply, p["pid"])
                        for role_id, reply in zip(REVIEWERS, reviews)
                    }
                    vetoes = sum(
                        review["verdict"] == "veto"
                        for review in p["reviews"].values()
                    )
                    gates_ok = all(ok for _, ok, _ in p["gates"])
                    state = judge.judge_state(
                        p["system"],
                        train_valid(p["metrics"]),
                        train_valid(p["baseline"]),
                        p["gates"],
                        vetoes,
                        len(self.tested),
                        p["action"],
                        show_gates=show_gates,
                    )
                    if show_gates:
                        state["gates"] = visible(p["gates"])
                        state["robustness"] = visible(p["robustness"])
                    p["judge"] = self._ask_judge(state)
                    choice = p["judge"]["choice"]
                    if (
                        vetoes == 0
                        and choice == "adopt"
                        and (gates_ok or not show_gates)
                    ):
                        p["pre_decision"] = "adopt"
                    else:
                        p["pre_decision"] = (
                            "redebate" if choice == "redebate" else "reject"
                        )
                    self._complete_proposal(p)

            self.status()
            if (
                any(p["decision"] == "adopt" for p in tested)
                and adopted_round is None
            ):
                adopted_round = self.round
            if (
                adopted_round is not None
                and self.round - adopted_round
                >= self.cfg["confirm_rounds_after_adopt"]
            ):
                break

        return self.finish(
            "budget" if self.over_budget else "done",
            {},
            facts,
            self.agenda,
        )

    def _test_proposals(self, proposals: list[dict]) -> list[dict]:
        tested = []
        for p in proposals:
            try:
                params = p["params"] if p["action"] == "tune" else {}
                if not isinstance(params, dict):
                    raise ValueError("params must be an object")
                p["params"] = ev.validate(p["system"], p["strategy"], params)
            except (ValueError, TypeError, OverflowError) as exc:
                self.history.append(
                    {
                        "pid": p["pid"],
                        "system": p["system"],
                        "strategy": p["strategy"],
                        "action": p["action"],
                        "params": p["params"],
                        "result": f"Invalid parameters: {scrub(str(exc))}",
                    }
                )
                continue
            key = ev.job_key(
                p["system"], p["strategy"], p["params"], p["action"]
            )
            if key in self.tested:
                continue
            print(
                f"  Backtesting {p['pid']} {p['strategy']} "
                f"{p['action']} {p['params']}",
                flush=True,
            )
            p.update(
                self.evaluate(
                    p, robustness=self.mode in ("full", "full_tools")
                )
            )
            self.tested.add(key)
            # Persist every completed test, even if a later LLM call fails.
            p["pre_decision"] = "pending"
            p["decision"] = "pending"
            self.save_proposal(p, "pending")
            tested.append(p)
        return tested

    @staticmethod
    def _review_table(proposals: list[dict], show_gates: bool) -> list[dict]:
        table = []
        for p in proposals:
            row = {
                key: p[key]
                for key in ("pid", "system", "strategy", "action", "params")
            }
            row["metrics"] = train_valid(p["metrics"])
            row["baseline"] = train_valid(p["baseline"])
            if show_gates:
                row["gates"] = visible(p["gates"])
                row["robustness"] = visible(p["robustness"])
            table.append(row)
        return table

    def _ask_judge(self, state: dict) -> dict:
        provider = self.provider_of("judge")
        self.status(speaker="judge")
        result = judge.ask_judge(self.llm, provider, visible(state))

        # ask_judge returns usage but not the provider substitution metadata.
        actual_provider = provider
        substitute = ""
        if (
            provider != "openai"
            and not self.mock
            and not self.llm.available.get(provider)
        ):
            actual_provider = "openai"
            substitute = self.llm.model_for(provider, ROLES["judge"].tier)
        data = {"verdict": result["choice"], "reason": result["reason"]}
        self.log(
            "verdict",
            "judge",
            Reply(
                provider=actual_provider,
                model=result["model"],
                text=jdump(data),
                data=data,
                tokens_in=result["tokens_in"],
                tokens_out=result["tokens_out"],
                cost=result["cost"],
                substitute=substitute,
                error=result["error"],
            ),
        )
        return result

    def _complete_proposal(self, p: dict):
        pre_decision = p["pre_decision"]
        decision = pre_decision
        if pre_decision == "adopt":
            held_out = p["metrics"]["holdout"]
            if p["action"] == "disable":
                confirmed = (held_out.get("pnl_usd", 0) or 0) < 0
            elif p["system"] == "range":
                confirmed = (held_out.get("pnl_usd", 0) or 0) > 0
            else:
                confirmed = (held_out.get("avg_ret_pct", 0) or 0) > 0
            decision = "adopt" if confirmed else "reject_holdout"
        p["decision"] = decision
        self.save_proposal(p, decision)

        # Agents receive only the pre-confirmation decision, never its outcome.
        history = {
            "pid": p["pid"],
            "system": p["system"],
            "strategy": p["strategy"],
            "action": p["action"],
            "params": p["params"],
            "valid": train_valid(p["metrics"])["valid"],
            "decision": pre_decision,
        }
        if self.mode != "single":
            history["vetoes"] = {
                role_id: review["reason"][:160]
                for role_id, review in p.get("reviews", {}).items()
                if review["verdict"] == "veto"
            }
            history["judge"] = p.get("judge", {}).get("choice")
        if self.mode in ("full", "full_tools"):
            history["gates_failed"] = [
                name for name, ok, _ in p["gates"] if not ok
            ]
        self.history.append(visible(history))
        print(
            f"  -> {p['pid']}: pre_decision={pre_decision}, "
            f"decision={decision}",
            flush=True,
        )

    # ---------- Proposal helpers ----------
    def collect(self, r: Reply, author: str, system: str | None) -> list[dict]:
        data = r.data if isinstance(r.data, dict) else {}
        proposals = data.get("proposals") or []
        if not isinstance(proposals, list):
            return []
        if author == "solo":
            proposals = proposals[:2 * self.cfg["proposals_per_researcher"]]
        out = []
        counts = {"trend": 0, "range": 0}
        for raw in proposals:
            if not isinstance(raw, dict):
                continue
            selected = raw.get("system") if system is None else system
            if selected not in counts:
                continue
            counts[selected] += 1
            action = "disable" if raw.get("action") == "disable" else "tune"
            if selected == "trend" and action == "disable":
                continue
            strategy = (
                "TREND" if selected == "trend" else str(raw.get("strategy", ""))
            )
            prefix = "T" if selected == "trend" else "G"
            out.append(
                {
                    "pid": f"R{self.round}-{prefix}{counts[selected]}",
                    "author": author,
                    "system": selected,
                    "strategy": strategy,
                    "action": action,
                    "params": raw.get("params") or {},
                    "rationale": str(raw.get("rationale", ""))[:1200],
                    "expected": str(raw.get("expected", ""))[:400],
                }
            )
        return out

    @staticmethod
    def normalize(final: list[dict], qd: dict | None) -> list[dict]:
        data = qd if isinstance(qd, dict) else {}
        normalized = {
            row.get("pid"): row
            for row in data.get("normalized") or []
            if isinstance(row, dict)
        }
        out = []
        for p in final:
            row = normalized.get(p["pid"])
            if row and row.get("reject"):
                continue
            if row and isinstance(row.get("params"), dict):
                p = {
                    **p,
                    "params": row["params"],
                    "note": row.get("note", ""),
                }
            out.append(p)
        return out

    @staticmethod
    def review_of(r: Reply, pid: str) -> dict:
        data = r.data if isinstance(r.data, dict) else {}
        for review in data.get("reviews") or []:
            if isinstance(review, dict) and review.get("pid") == pid:
                return {
                    "verdict": (
                        "veto" if review.get("verdict") == "veto" else "pass"
                    ),
                    "reason": str(review.get("reason", "")),
                }
        # Fail closed: a reviewer that could not be reached, or that did not answer for this
        # proposal, blocks adoption. (The original system treated this case as a pass.)
        return {
            "verdict": "veto",
            "reason": (
                f"Review call failed ({scrub(r.error)[:80]}); fail-closed veto."
                if r.error
                else "No review returned for this proposal; fail-closed veto."
            ),
            "failed": True,
        }

    def save_proposal(self, p: dict, decision: str):
        p["holdout"] = p["metrics"]["holdout"]
        p["baseline_holdout"] = p["baseline"]["holdout"]
        values = {
            "session_id": self.sid,
            "pid": p["pid"],
            "round": self.round,
            "author": p["author"],
            "system": p["system"],
            "strategy": p["strategy"],
            "action": p["action"],
            "params": jdump(p["params"]),
            "rationale": p.get("rationale", ""),
            "metrics": jdump(train_valid(p["metrics"])),
            "baseline": jdump(train_valid(p["baseline"])),
            "robustness": jdump(p.get("robustness", {})),
            "gates": jdump(p["gates"]),
            "reviews": jdump(p.get("reviews", {})),
            "judge": jdump(p.get("judge", {})),
            "holdout": jdump(p["holdout"]),
            "baseline_holdout": jdump(p["baseline_holdout"]),
            "pre_decision": p.get("pre_decision", decision),
            "decision": decision,
        }
        existing = self.con.execute(
            "SELECT id FROM proposals WHERE session_id=? AND pid=?",
            (self.sid, p["pid"]),
        ).fetchone()
        if existing:
            assignments = ", ".join(f"{key}=?" for key in values)
            self.con.execute(
                f"UPDATE proposals SET {assignments} WHERE id=?",
                (*values.values(), existing[0]),
            )
        else:
            columns = ", ".join(values)
            placeholders = ", ".join("?" for _ in values)
            self.con.execute(
                f"INSERT INTO proposals ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
        self.con.commit()

    # ---------- Summary and report ----------
    def finish(self, status: str, extra: dict, facts: dict, agenda=None) -> dict:
        rows = self.con.execute(
            """SELECT pid, system, strategy, action, params, metrics,
                      baseline, holdout, baseline_holdout, judge,
                      pre_decision, decision
               FROM proposals WHERE session_id=? ORDER BY id""",
            (self.sid,),
        ).fetchall()
        decided = []
        for row in rows:
            (
                pid, system, strategy, action, params, metrics, baseline,
                held_out, baseline_held_out, verdict, pre_decision, decision,
            ) = row
            decided.append(
                {
                    "pid": pid,
                    "system": system,
                    "strategy": strategy,
                    "action": action,
                    "params": json.loads(params),
                    "metrics": json.loads(metrics),
                    "baseline": json.loads(baseline),
                    "holdout": json.loads(held_out) if held_out else None,
                    "baseline_holdout": (
                        json.loads(baseline_held_out)
                        if baseline_held_out else None
                    ),
                    "judge": json.loads(verdict or "{}").get("choice"),
                    "pre_decision": pre_decision,
                    "decision": decision,
                }
            )

        memo = {}
        if status == "done" and self.over_budget:
            status = "budget"
        if self.mode != "single" and status not in ("halted", "error"):
            # Do not feed final decisions or held-out outcomes to the chair.
            memo_rows = [
                {
                    key: value
                    for key, value in row.items()
                    if key not in (
                        "holdout", "baseline_holdout", "decision",
                        "pre_decision",
                    )
                }
                | {"decision": row["pre_decision"]}
                for row in decided
            ]
            reply = self.say(
                "memo",
                "cio",
                "Output the memo-step JSON. The decisions below are committee "
                "recommendations before separate offline confirmation.\n"
                f"Session status: {status}\n"
                f"Agenda:\n{prompt_json(agenda)}\n"
                f"Proposals and recommendations:\n{prompt_json(memo_rows)}\n"
                f"Costs:\n{prompt_json(self.costs)}\n"
                "Recommendations only: no configuration was changed and "
                "no order was placed.",
            )
            memo = reply.data or {"memo": reply.text}
        if status == "done" and self.over_budget:
            status = "budget"

        tokens_in, tokens_out, calls, errors = self.con.execute(
            """SELECT COALESCE(SUM(tokens_in), 0),
                      COALESCE(SUM(tokens_out), 0),
                      COUNT(*),
                      COALESCE(SUM(CASE
                          WHEN COALESCE(error, '') <> '' THEN 1 ELSE 0 END), 0)
               FROM messages WHERE session_id=?""",
            (self.sid,),
        ).fetchone()
        summary = {
            **extra,
            "status": status,
            "mode": self.mode,
            "label": self.label,
            "rounds": self.round,
            "proposals": len(decided),
            "adopted": [
                row["pid"] for row in decided if row["decision"] == "adopt"
            ],
            "pre_adopted": [
                row["pid"]
                for row in decided
                if row["pre_decision"] == "adopt"
            ],
            "cost_usd": sum(self.costs.values()),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "calls": calls,
            "errors": errors,
            "memo": memo.get("memo", ""),
            "next_steps": memo.get("next_steps", []),
            "watch": memo.get("watch", []),
        }
        self.status(
            status=status,
            ended=now_utc().strftime("%Y-%m-%d %H:%M:%S"),
            speaker="",
            summary=jdump(summary),
        )
        path = self.write_report(summary, decided, facts)
        print(
            f"Finished: {status}; rounds={self.round}; "
            f"proposals={len(decided)}; adopted={summary['adopted']}; "
            f"report={path}",
            flush=True,
        )
        return summary

    def write_report(self, summary: dict, decided: list[dict], facts: dict) -> Path:
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / (
            f"session_{self.sid}_{self.mode}{'_mock' if self.mock else ''}.md"
        )
        messages = self.con.execute(
            """SELECT ts, round, stage, title, provider, model, substitute,
                      text, cost, citations, error, tool_calls
               FROM messages WHERE session_id=? ORDER BY id""",
            (self.sid,),
        ).fetchall()

        def cell(value):
            text = value if isinstance(value, str) else jdump(value)
            return text.replace("|", "\\|").replace("\n", "<br>")

        lines = [
            f"# Investment Committee: Session {self.sid} ({self.mode}"
            f"{', mock' if self.mock else ''})",
            "",
            f"- Status: {summary['status']}",
            f"- Label: {self.label or '(none)'}",
            f"- Rounds: {summary['rounds']}; proposals: {summary['proposals']}",
            f"- Adopted: {', '.join(summary['adopted']) or '(none)'}",
            f"- Pre-adopted: {', '.join(summary['pre_adopted']) or '(none)'}",
            "- Estimated cost: "
            + ", ".join(
                f"{provider} ${cost:.3f}"
                for provider, cost in self.costs.items()
            )
            + f"; total ${summary['cost_usd']:.3f}",
            f"- Tokens: {summary['tokens_in']} input, "
            f"{summary['tokens_out']} output; calls: {summary['calls']}; "
            f"errors: {summary['errors']}",
            "",
            "Recommendations only: no configuration was changed and no order was placed.",
            "",
            "## Memo",
            "",
            str(summary.get("memo") or "(No memo.)"),
            "",
        ]
        for key, title in (
            ("halt_reason", "Halt reason"),
            ("error", "Error"),
            ("next_steps", "Next steps"),
            ("watch", "Watch"),
        ):
            if summary.get(key):
                value = summary[key]
                lines.extend(
                    [
                        f"### {title}",
                        "",
                        value if isinstance(value, str) else jdump(value),
                        "",
                    ]
                )

        lines.extend(
            [
                "## Proposals",
                "",
                "| Proposal | System | Strategy | Action | Parameters | "
                "Validation | Judge | Holdout | Baseline holdout | "
                "Pre-decision | Final decision |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in decided:
            columns = [
                row["pid"],
                row["system"],
                row["strategy"],
                row["action"],
                row["params"],
                row["metrics"]["valid"],
                row["judge"],
                row["holdout"],
                row["baseline_holdout"],
                row["pre_decision"],
                row["decision"],
            ]
            lines.append("| " + " | ".join(map(cell, columns)) + " |")

        lines.extend(["", "## Transcript", ""])
        for (
            ts, rnd, stage, title, provider, model, substitute, text,
            cost, citations, error, tool_calls,
        ) in messages:
            substitution = (
                f"; substitute for {substitute}" if substitute else ""
            )
            lines.extend(
                [
                    f"### Round {rnd} / {stage} / {title}",
                    "",
                    f"{ts} UTC; {provider} / {model}{substitution}; "
                    f"${cost:.3f}; tool calls: {tool_calls}",
                    "",
                ]
            )
            if error:
                lines.extend([f"> Error: {scrub(error)}", ""])
            # Indented blocks cannot be terminated by fences in model output.
            lines.extend(
                "    " + line
                for line in (text or "").strip()[:6000].splitlines()
            )
            sources = json.loads(citations or "[]")
            if sources:
                lines.extend(
                    [
                        "",
                        "Sources: "
                        + " ".join(
                            f"[{index + 1}]({url})"
                            for index, url in enumerate(sources[:10])
                        ),
                    ]
                )
            lines.append("")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # ---------- Deterministic mock replies ----------
    def _mock_reply(self, provider, model, system, user) -> Reply:
        rng = random.Random(len(user) + self.round)
        match = re.search(r"ROLE_ID: (\w+)", system)
        role_id = match.group(1) if match else ""
        pids = sorted(set(re.findall(r'"pid"\s*:\s*"(R\d+-[TG]\d+)"', user)))

        def trend_proposal():
            return {
                "system": "trend",
                "strategy": "TREND",
                "action": "tune",
                "params": {
                    "er_min": round(rng.uniform(0.2, 0.35), 2),
                    "stop_atr": round(rng.uniform(1.6, 2.6), 1),
                },
                "rationale": "mock",
                "expected": "mock",
            }

        def disable_proposal():
            return {
                "system": "range",
                "strategy": "S1_atr_reversion",
                "action": "disable",
                "params": {},
                "rationale": "mock",
            }

        if role_id == "data_engineer":
            data = {"ok": True, "issues": [], "halt_reason": ""}
        elif role_id == "cio":
            if re.search(r"\bmemo\b", user, re.I):
                data = {
                    "memo": "Mock session: workflow testing only.",
                    "adopt": [],
                    "watch": [],
                    "next_steps": ["Connect real models."],
                }
            else:
                data = {
                    "agenda": [
                        {"system": "trend", "strategy": "TREND", "why": "mock"},
                        {
                            "system": "range",
                            "strategy": "B2_range_with_halts",
                            "why": "mock",
                        },
                    ]
                }
        elif role_id == "researcher_trend":
            data = {"proposals": [trend_proposal()], "comments": "mock"}
        elif role_id == "researcher_range":
            data = {
                "proposals": [
                    {
                        "system": "range",
                        "strategy": "B2_range_with_halts",
                        "action": "tune",
                        "params": {
                            "k": round(rng.uniform(0.1, 0.3), 2),
                            "sl": round(rng.uniform(0.6, 1.2), 1),
                        },
                        "rationale": "mock",
                        "expected": "mock",
                    },
                    disable_proposal(),
                    {
                        "system": "range",
                        "strategy": "C1_risk_combo",
                        "action": "tune",
                        "params": {"x": 1},
                        "rationale": "Whitelist test",
                    },
                ],
                "comments": "mock",
            }
        elif role_id in REVIEWERS:
            data = {
                "reviews": [
                    {
                        "pid": pid,
                        "verdict": "veto" if rng.random() < 0.15 else "pass",
                        "reason": "mock",
                    }
                    for pid in pids
                ],
                "summary": "mock",
            }
        elif role_id == "quant_dev":
            data = {"normalized": []}
        elif role_id == "judge":
            data = {"verdict": "adopt", "reason": "mock"}
        elif role_id == "solo":
            if '"pid"' in user:
                data = {
                    "decisions": [
                        {"pid": pid, "decision": "adopt", "reason": "mock"}
                        for pid in pids
                    ]
                }
            else:
                data = {
                    "proposals": [trend_proposal(), disable_proposal()]
                }
        else:
            data = {"summary": "mock"}
        return Reply(
            provider,
            model,
            jdump(data),
            data=data,
            tokens_in=1000,
            tokens_out=200,
            cost=0.0,
            citations=(
                ["https://example.com/mock"]
                if provider == "perplexity" else []
            ),
        )


def run_session(
    mode, mock=False, max_rounds=None, db_path=None, label=""
) -> dict:
    """Run a session, persist scrubbed failures, and always close evaluators."""
    council = Council(
        mode=mode,
        mock=mock,
        max_rounds=max_rounds,
        db_path=db_path,
        label=label,
    )
    try:
        summary = council.run()
        return {**summary, "session_id": council.sid}
    except Exception:
        error = scrub(traceback.format_exc()[-2000:])
        print(error, flush=True)
        try:
            council.finish(
                "error",
                {"error": error},
                council.facts,
                council.agenda,
            )
        except Exception:
            # Preserve the original exception if report generation also fails.
            try:
                previous = council.con.execute(
                    "SELECT summary FROM sessions WHERE id=?",
                    (council.sid,),
                ).fetchone()
                summary = json.loads(previous[0]) if previous and previous[0] else {}
                summary.update(
                    {
                        "status": "error",
                        "mode": council.mode,
                        "label": council.label,
                        "error": error,
                    }
                )
                council.status(
                    status="error",
                    ended=now_utc().strftime("%Y-%m-%d %H:%M:%S"),
                    speaker="",
                    summary=jdump(summary),
                )
            except Exception as storage_error:
                print(
                    f"Could not persist session error: {scrub(str(storage_error))}",
                    flush=True,
                )
        raise
    finally:
        try:
            if council.range_ev is not None:
                council.range_ev.close()
        finally:
            council.con.close()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Run the recommendation-only investment committee."
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use deterministic mock LLM replies; run real offline backtests.",
    )
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--label", default="")
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args()
    run_session(
        args.mode,
        mock=args.mock,
        max_rounds=args.max_rounds,
        db_path=args.db,
        label=args.label,
    )


if __name__ == "__main__":
    main()
