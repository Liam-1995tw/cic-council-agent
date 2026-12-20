"""One interface for every LLM provider. OpenAI (Responses API) is the primary provider.

call(provider, model, system, user) -> Reply(text, data, usage, cost, citations)
- API keys come only from environment variables (optionally loaded from a local .env file that is git-ignored).
- Claude and Perplexity are optional. When their key is missing, the call is served by the OpenAI model of
  the same tier and Reply.substitute records the model that was originally requested.
- mock=True: no API call at all; a deterministic fake reply is produced (used by the tests).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

_clients: dict = {}
_lock = threading.Lock()
KEY_NAMES = {"openai": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables are never overwritten."""
    path = path or Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env_key(name: str) -> str | None:
    k = os.environ.get(name)
    return k.strip() if k else None


@dataclass
class Reply:
    provider: str
    model: str
    text: str
    data: dict | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    citations: list = field(default_factory=list)
    substitute: str = ""          # model originally requested when another provider served the call
    error: str = ""
    tool_calls: int = 0


def parse_json(text: str) -> dict | None:
    """First JSON object in the reply (a ```json fence or surrounding prose is tolerated)."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    cand = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        v = json.loads(cand)
        return v if isinstance(v, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def scrub(msg: str) -> str:
    """Remove anything that looks like a credential or request id from an error message before it is stored."""
    msg = re.sub(r"(sk|pplx|key)-[A-Za-z0-9_\-]{8,}", "[redacted-key]", msg)
    msg = re.sub(r"req_[A-Za-z0-9]{8,}", "[request-id]", msg)
    return msg[:300]


class LLM:
    def __init__(self, cfg: dict, mock: bool = False, mock_fn=None):
        self.cfg, self.mock, self.mock_fn = cfg, mock, mock_fn
        load_dotenv()
        self.available = {p: bool(env_key(k)) for p, k in KEY_NAMES.items()}

    def model_for(self, provider: str, tier: str) -> str:
        return self.cfg["models"][provider][tier]

    def price(self, model: str, tin: int, tout: int, requests: int = 1) -> float:
        p = self.cfg["pricing"].get(model, {"input": 0, "output": 0})
        return tin * p["input"] / 1e6 + tout * p["output"] / 1e6 + requests * p.get("per_request", 0)

    def openai_client(self):
        from openai import OpenAI
        with _lock:
            if "openai" not in _clients:
                _clients["openai"] = OpenAI(api_key=env_key("OPENAI_API_KEY"))
        return _clients["openai"]

    # ---------- public ----------
    def call(self, provider: str, tier: str, system: str, user: str, want_json: bool = True) -> Reply:
        model, sub = self.model_for(provider, tier), ""
        if provider != "openai" and not self.available.get(provider) and not self.mock:
            sub, provider, model = model, "openai", self.model_for("openai", tier)
        if self.mock:
            r = self.mock_fn(provider, model, system, user)
        else:
            r = self._with_retry(provider, model, system, user)
            if want_json and r.data is None and not r.error:
                # one repair attempt: ask for JSON only
                r2 = self._with_retry(provider, model, system,
                                      user + "\n\n(The previous reply could not be parsed as JSON. Output exactly one JSON object and nothing else.)")
                r2.tokens_in += r.tokens_in
                r2.tokens_out += r.tokens_out
                r2.cost += r.cost
                r = r2
        r.substitute = sub
        return r

    def _with_retry(self, provider, model, system, user, tries: int = 3) -> Reply:
        last = ""
        for i in range(tries):
            try:
                r = getattr(self, f"_{provider}")(model, system, user)
                r.data = parse_json(r.text)
                return r
            except Exception as e:      # network / rate limit: back off, and finally return the error so the session continues
                last = scrub(f"{type(e).__name__}: {e}")
                time.sleep(3 * (i + 1))
        return Reply(provider, model, "", error=last)

    # ---------- providers ----------
    def _openai(self, model, system, user) -> Reply:
        resp = self.openai_client().responses.create(model=model, instructions=system, input=user)
        u = resp.usage
        return Reply("openai", model, resp.output_text, tokens_in=u.input_tokens, tokens_out=u.output_tokens,
                     cost=self.price(model, u.input_tokens, u.output_tokens, 0))

    def _claude(self, model, system, user) -> Reply:
        import anthropic
        c = _clients.get("claude") or _clients.setdefault("claude", anthropic.Anthropic(api_key=env_key("ANTHROPIC_API_KEY")))
        resp = c.messages.create(model=model, max_tokens=16000, system=system, messages=[{"role": "user", "content": user}])
        if resp.stop_reason == "refusal":
            return Reply("claude", model, "", error="refusal")
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        tin = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        return Reply("claude", model, text, tokens_in=tin, tokens_out=u.output_tokens or 0,
                     cost=self.price(model, tin, u.output_tokens or 0, 0))

    def _perplexity(self, model, system, user) -> Reply:
        from openai import OpenAI
        c = _clients.get("pplx") or _clients.setdefault(
            "pplx", OpenAI(api_key=env_key("PERPLEXITY_API_KEY"), base_url="https://api.perplexity.ai"))
        resp = c.chat.completions.create(model=model, messages=[{"role": "system", "content": system},
                                                                {"role": "user", "content": user}])
        text = resp.choices[0].message.content or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models prepend a thinking block
        extra = resp.model_extra or {}
        cites = extra.get("citations") or [s.get("url") for s in extra.get("search_results") or [] if s.get("url")]
        u = resp.usage
        return Reply("perplexity", model, text, tokens_in=u.prompt_tokens, tokens_out=u.completion_tokens,
                     cost=self.price(model, u.prompt_tokens, u.completion_tokens, 1), citations=list(cites or []))
