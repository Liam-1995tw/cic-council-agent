# Security and privacy notes

- **Secrets.** API keys are read only from environment variables (optionally from a local `.env`, which is git-ignored).
  No key, token, account id or exchange credential is stored in this repository. `.env.example` lists variable names only.
- **No trading capability.** The repository contains no order-execution code and no exchange authentication.
  Market data comes from public endpoints and is shipped as a frozen snapshot. The council only writes a recommendation memo.
- **Fail closed.** A reviewer whose call fails counts as a veto. Hard gates are evaluated by code, never by a model.
- **Holdout isolation.** Holdout metrics are stored for offline analysis but are stripped from every prompt and tool result.
- **Logs.** Run databases and session reports (`data/runs/`, `reports/`) are git-ignored because they hold raw model output.
  Error strings are scrubbed of key-like and request-id-like tokens before they are stored. The historical log is published
  only as a numbers-only export (`data/sessions_sanitized.jsonl`) with all free text removed.
- **Before committing** run `python scripts/secret_scan.py`; it must report 0 findings.
- **Third-party data flow.** Prompts sent to the LLM vendor contain market statistics and backtest numbers only; no personal data.
