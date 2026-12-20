"""Budgeted research tools and an OpenAI Responses API researcher agent."""

from __future__ import annotations

import json
from typing import Any

from council import evaluate as ev
from council.llm import Reply, parse_json, scrub


def _visible(value: Any) -> Any:
    """Normalize containers and omit held-out segments at every nesting level."""
    if value is int:
        return "int"
    if isinstance(value, dict):
        return {
            key: _visible(item)
            for key, item in value.items()
            if key != "holdout"
        }
    if isinstance(value, (tuple, list)):
        return [_visible(item) for item in value]
    return value


def _json_dict(value: dict) -> dict:
    """Return a detached, JSON-serializable dictionary of visible values."""
    return json.loads(json.dumps(_visible(value), ensure_ascii=False, default=str))


def _error(exc: Exception) -> dict:
    """Return a bounded, credential-scrubbed tool error."""
    return {"error": scrub(f"{type(exc).__name__}: {exc}")[:300]}


class Toolbox:
    """Expose training and validation research tools with dispatch accounting."""

    def __init__(self, council):
        self.council = council
        self.calls = 0
        self.log = []

    def list_tunable(self) -> dict:
        """List tunable parameters without exposing held-out segments."""
        try:
            return _json_dict(ev.whitelist())
        except Exception as exc:
            return _error(exc)

    def get_baseline(self, system: str, strategy: str) -> dict:
        """Return baseline metrics for training and validation only."""
        try:
            if system == "trend":
                strategy = "TREND"
            baseline = self.council.baseline(system, strategy)
            return _json_dict(
                {"train": baseline["train"], "valid": baseline["valid"]}
            )
        except Exception as exc:
            return _error(exc)

    def run_backtest(self, system: str, strategy: str, params: dict) -> dict:
        """Validate overrides and return training and validation backtest results."""
        try:
            if system == "trend":
                strategy = "TREND"
            try:
                cleaned = ev.validate(system, strategy, params)
            except ValueError as exc:
                return {"error": str(exc)}

            result = self.council.evaluate(
                {
                    "system": system,
                    "strategy": strategy,
                    "action": "tune",
                    "params": cleaned,
                },
                robustness=False,
            )
            return _json_dict(
                {
                    "params": cleaned,
                    "train": result["metrics"]["train"],
                    "valid": result["metrics"]["valid"],
                    "baseline_valid": result["baseline"]["valid"],
                    "gates": [
                        [name, ok, value]
                        for name, ok, value in result["gates"]
                    ],
                }
            )
        except Exception as exc:
            return _error(exc)

    def dispatch(self, name: str, arguments_json: str) -> str:
        """Execute an allowed tool and count and log every dispatch attempt."""
        self.calls += 1
        arguments = arguments_json
        try:
            arguments = json.loads(arguments_json)
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object.")

            tools = {
                "list_tunable": self.list_tunable,
                "get_baseline": self.get_baseline,
                "run_backtest": self.run_backtest,
            }
            if name not in tools:
                raise ValueError(f"Unknown tool: {name}")

            result = tools[name](**arguments)
            output = json.dumps(result, ensure_ascii=False, default=str)
        except Exception as exc:
            result = _error(exc)
            output = json.dumps(result, ensure_ascii=False, default=str)

        self.log.append(
            {"tool": name, "args": arguments, "ok": "error" not in result}
        )
        return output


TOOL_SPECS = [
    {
        "type": "function",
        "name": "list_tunable",
        "description": (
            "List allowed systems, strategies, and tunable parameter bounds. "
            "Research results cover only the training and validation periods. "
            "Each call consumes tool budget."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "get_baseline",
        "description": (
            "Get baseline metrics. Results cover only the training and "
            "validation periods. Each call consumes tool budget. "
            "For trend, strategy is ignored and normalized to TREND."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "system": {"type": "string", "enum": ["range", "trend"]},
                "strategy": {"type": "string"},
            },
            "required": ["system", "strategy"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "run_backtest",
        "description": (
            "Validate parameter overrides and backtest a tuning proposal "
            "without robustness testing. Results cover only the training and "
            "validation periods. Each call consumes tool budget. "
            "For trend, strategy is ignored and normalized to TREND."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "system": {"type": "string", "enum": ["range", "trend"]},
                "strategy": {"type": "string"},
                "params": {
                    "type": "object",
                    "description": (
                        "Parameter overrides using names and bounds returned "
                        "by list_tunable."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["system", "strategy", "params"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


def run_tool_agent(
    llm,
    model: str,
    system: str,
    user: str,
    toolbox: Toolbox,
    max_calls: int,
) -> Reply:
    """Run a budgeted researcher, retaining usage across all API responses."""
    tokens_in = 0
    tokens_out = 0

    try:
        if llm.mock:
            # Dispatch invokes each method once and records both mock tool calls.
            toolbox.dispatch(
                "get_baseline",
                json.dumps(
                    {"system": "trend", "strategy": "TREND"},
                    ensure_ascii=False,
                ),
            )
            toolbox.dispatch(
                "run_backtest",
                json.dumps(
                    {
                        "system": "trend",
                        "strategy": "TREND",
                        "params": {"er_min": 0.3},
                    },
                    ensure_ascii=False,
                ),
            )
            reply = llm.mock_fn("openai", model, system, user)
            reply.tool_calls = toolbox.calls
            return reply

        client = llm.openai_client()
        input_items = [
            {
                "role": "user",
                "content": (
                    user
                    + f"\n\nYou may call tools up to {max_calls} times. "
                    "Each tool call consumes budget, including failed calls. "
                    "You must finish with exactly one JSON object in the "
                    "required format and nothing else."
                ),
            }
        ]
        turns = 0

        while True:
            final_request = (
                toolbox.calls >= max_calls or turns >= max_calls + 2
            )
            options = {}
            if final_request:
                input_items.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool budget exhausted. Output your final JSON now."
                        ),
                    }
                )
                options["tool_choice"] = "none"

            resp = client.responses.create(
                model=model,
                instructions=system,
                input=input_items,
                tools=TOOL_SPECS,
                **options,
            )
            usage = getattr(resp, "usage", None)
            if usage is not None:
                tokens_in += getattr(usage, "input_tokens", 0) or 0
                tokens_out += getattr(usage, "output_tokens", 0) or 0

            turns += 1
            function_calls = [
                item
                for item in resp.output
                if getattr(item, "type", None) == "function_call"
            ]
            if final_request or not function_calls:
                break

            # Preserve the original output items, including any reasoning items
            # required by the Responses API when continuing tool execution.
            input_items.extend(resp.output)
            for item in function_calls:
                if toolbox.calls < max_calls:
                    output = toolbox.dispatch(item.name, item.arguments)
                else:
                    # Every call needs a matching output, but excess calls must
                    # not execute tools or exceed the dispatch budget.
                    output = json.dumps(
                        {"error": "Tool budget exhausted. Tool was not executed."},
                        ensure_ascii=False,
                        default=str,
                    )
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": output,
                    }
                )

        text = resp.output_text
        return Reply(
            "openai",
            model,
            text=text,
            data=parse_json(text),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=llm.price(model, tokens_in, tokens_out, 0),
            tool_calls=toolbox.calls,
        )
    except Exception as exc:
        return Reply(
            "openai",
            model,
            "",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            error=scrub(f"{type(exc).__name__}: {exc}"),
            tool_calls=toolbox.calls,
        )
