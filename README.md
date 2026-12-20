# cic-council-agent

CIC Council — a course project for **EE 628 Deep Learning, Stevens Institute of Technology**.

## Overview

CIC Council is a tool-grounded, multi-agent LLM “investment committee” that reviews parameter-change and disable proposals for a paper-traded Bitcoin **BTC-USDT perpetual** trading system.

The council consists of **13 role agents plus a judge**. Proposals are backtested by code, hard gates are decided by code, and four reviewers hold veto rights and fail closed. A separate holdout period is hidden from every agent.

**The output is a recommendation memo only. The system never changes configuration and never places orders.**

OpenAI's Responses API is the primary provider. Claude and Perplexity are optional per-role overrides configured in `council.yaml`. If an override's API key is absent, the call falls back to the OpenAI model of the same tier, and the substitution is logged.

## Architecture

```text
Facts snapshot
      |
      v
Data engineer
      |
      v
Attribution + strategist
      |
      v
CIO agenda
      |
      v
+------------------------------------------------------+
| Researchers propose (optionally with tools)           |
|       |                                              |
|       v                                              |
| Evidence                                             |
|       |                                              |
|       v                                              |
| Revision                                             |
|       |                                              |
|       v                                              |
| PM ranking + quant-dev normalisation                  |
|       |                                              |
|       v                                              |
| Code backtests                                       |
|       |                                              |
|       v                                              |
| Hard gates (code)                                    |
|       |                                              |
|       v                                              |
| 4 reviewers (veto; fail closed)                       |
|       |                                              |
|       v                                              |
| Judge                                                |
+------------------------------------------------------+
                    x rounds
                       |
                       v
                    CIO memo
                       |
                       v
              Offline holdout check
```

Training and validation evidence are visible to agents; holdout evidence is not. The offline holdout check follows the memo and is not fed back into agent deliberation.

The backtest tools are offline and side-effect free. Parameter overrides are checked against a whitelist, including allowed values and numeric bounds. Code-controlled gates include performance, sample-size, drawdown, cost, perturbation, and liquidation checks, as applicable to each system.

Session settings in `council.yaml` control debate rounds, stopping conditions, proposal limits, researcher tool-call limits, and estimated spending. The round limit is a safety cap, not a cost cap.

### Modes

| Mode | Purpose |
| --- | --- |
| `single` | Single-agent mode. |
| `llm_review` | LLM-review mode. |
| `full` | Full council workflow. |
| `full_tools` | Full council workflow with tool-using researchers. |

## Repository layout

| Location | Contents |
| --- | --- |
| `council/` | Council orchestration and agent workflow. |
| `engine/trend/` | Daily, long-only trend backtesting system. |
| `engine/range/` | Intraday range strategies and simulation on minute bars. |
| `experiments/` | Retrospective analysis, ablations, session export, and figure generation. |
| `dashboard/` | Streamlit dashboard and screenshot utility. |
| `data/snapshot/` | Frozen public market-data snapshot. |
| `data/results/` | Experiment results. |
| `tests/` | Test suite. |
| `scripts/` | Supporting utilities, including secret scanning. |

## Quick start

Use **Python 3.11+**.

Install dependencies:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` for provider-backed runs. Keep credentials out of source files and version control.

Run the mock council without an API key:

```bash
python -m council.run --mock --mode full
```

Run the tool-enabled council:

```bash
python -m council.run --mode full_tools --max-rounds 2
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

Run the screenshot utility:

```bash
python dashboard/screenshots.py
```

Run tests:

```bash
pytest
```

## Reproducing the experiments

### Retrospective analysis

The original raw session log is **not distributed**. The repository includes the sanitised, numbers-only export at `data/sessions_sanitized.jsonl`.

If you have the original database, replace the placeholder below with its location:

```bash
python experiments/retrospective.py --db "<original council.db>"
```

The sanitised export is not the original database required by this command.

### Ablation runs and analysis

```bash
python experiments/ablation.py run --n 5 --max-rounds 2 --budget 40
python experiments/ablation.py analyze
```

Provider-backed experiment runs require the corresponding environment configuration. Recorded costs are estimates based on the project's price table.

### Session export and figures

```bash
python experiments/export_sessions.py
python experiments/make_figures.py
```

## Results

## Results (real runs)

Five sessions per configuration, two rounds, OpenAI only. A recommendation is counted as a false adoption when it fails the check on the hidden holdout (`experiments/ablation.py` holds the exact definition).

| Configuration | Proposals tested | Recommended | False adoptions | Recall | Cost / session |
|---|---|---|---|---|---|
| A single agent | 43 | 42 | 9 | 33/33 | $0.20 |
| B LLM review only | 17 | 8 | 0 | 8/12 | $0.70 |
| C full council | 26 | 17 | 0 | 17/21 | $0.89 |
| D full council + tools | 18 | 9 | 0 | 9/14 | $1.07 |

How to read this honestly: the nine false adoptions of the single agent were all trend parameter changes. Every recommendation of B, C and D was a *disable* of a losing range strategy, and B (no code gates) also had zero false adoptions, so this sample does not show an extra benefit of code gates over LLM review. Tool-using researchers (D) cost more and produced no recommended parameter change. Sample sizes are small; the comparison is descriptive.

Retrospective audit of the original multi-vendor council (79 sessions): 958 of 1,851 LLM calls failed, and 147 of 158 adoptions were recorded while at least two of the four reviewers were unreachable, because a failed review counted as a pass. The rebuilt council fails closed.

### Tokens and cost actually spent

| Group | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|
| Historical multi-vendor council (79 sessions, 2026-10-05 to 2026-12-20) | 1,851 | 4,569,835 | 1,039,264 | 42.40 |
| Ablation, rebuilt council (OpenAI only) | 401 | 1,911,826 | 264,540 | 14.35 |
| Development | 135 | 776,706 | 163,006 | 7.61 |
| **Total** | 2,387 | 7,258,367 | 1,466,810 | 64.36 |

Token counts are recorded per call; costs are tokens times the price table in `council/council.yaml`, not vendor invoices. Details: `data/results/cost_ledger.json`.

![Council session page](docs/screenshots/dash_session_top.png)


## Data

The repository uses a frozen snapshot of **public OKX market data**. No exchange API key is needed for the market data.

| System | Bars | Snapshot coverage |
| --- | --- | --- |
| Trend | Daily | 2020-01-01 through 2026-12-19 |
| Range | 1-minute | 2025-10-02 through 2026-10-01 |

The fixed split boundaries are exactly those defined in `evaluate.py`:

| System | Segment | Start | End | Agent visibility |
| --- | --- | --- | --- | --- |
| Trend | Train | 2020-01-01 | 2023-12-31 | Visible |
| Trend | Validation | 2024-01-01 | 2025-09-30 | Visible |
| Trend | Holdout | 2025-10-01 | 2099-01-01 | Hidden |
| Range | Train | 2025-10-02 | 2026-06-01 | Visible |
| Range | Validation | 2026-06-02 | 2026-08-01 | Visible |
| Range | Holdout | 2026-08-02 | 2026-10-01 | Hidden |

The trend holdout's configured end boundary extends beyond the snapshot. It does not imply data availability beyond 2026-12-19. Trend trades are assigned to segments by entry date; range results are segmented by simulation date.

## Security and privacy

- Supply keys only through environment variables or the git-ignored `.env` file.
- The repository contains no exchange credentials and no order-execution code.
- Run databases and logs are git-ignored.
- Error messages are scrubbed.
- The distributed session export is sanitised and numbers-only; the raw log is not distributed.
- Before every commit, run the secret scanner:

  ```bash
  python scripts/secret_scan.py
  ```

  It must report **0 findings** before a commit.

## Limitations

- **Small holdout samples:** Offline holdout results provide limited evidence.
- **One frozen snapshot:** Results do not establish robustness across other datasets or future market conditions.
- **LLM run-to-run variance:** Repeated runs can produce different proposals and recommendations.
- **Estimated pricing:** The price table in `council.yaml` is the project's own estimate, not an authoritative vendor price list. Check vendor pricing before relying on reported costs.
- **No live web search in OpenAI-only mode:** Tool-enabled research should not be interpreted as live web access in that configuration.

## Disclaimer

This project is for **research and education only**. It is **not investment advice**. It is limited to **paper trading** and produces recommendations, not configuration changes or orders.
