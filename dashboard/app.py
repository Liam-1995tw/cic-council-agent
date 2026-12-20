"""Read-only dashboard for the frozen snapshot and committed research results."""

from pathlib import Path
import json
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(layout="wide", page_title="CIC Council - Mission Control")

RED, BLUE, TEAL, AMBER, GREY, INK = (
    "#CD0038", "#2E5C8A", "#1BAF7A", "#EDA100", "#B4BAC4", "#1F2328"
)
COLORS = [BLUE, TEAL, RED, AMBER, GREY, INK]
MODES = {
    "single": "A  Single agent",
    "llm_review": "B  Multi-agent, LLM review only",
    "full": "C  Full council (gates + veto + judge)",
    "full_tools": "D  Full council + tool-using researchers",
}
PAGES = {
    "market": "Market & System", "backtest": "Backtest",
    "session": "Council Session", "ablation": "Ablation",
    "cost": "Cost & Reliability",
}
SEGMENTS = ["train", "valid", "holdout"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = COLORS


@st.cache_data(show_spinner=False)
def read_result(name):
    path = ROOT / "data" / "results" / name
    try:
        if path.suffix == ".csv":
            return pd.read_csv(path), None, False
        with path.open(encoding="utf-8") as handle:
            return json.load(handle), None, False
    except FileNotFoundError:
        return None, f"Missing committed file: data/results/{name}", True
    except Exception as exc:
        return None, f"Cannot read {name}: {exc}", False


def result(name):
    value, error, _ = read_result(name)
    if error:
        st.info(error)
    return value


@st.cache_data(show_spinner=False)
def snapshot():
    try:
        from engine.trend import data
        cfg = data.load_config()
        df = data.daily().copy()
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
        df = df.sort_values("date").reset_index(drop=True)
        if df.empty:
            raise ValueError("The frozen daily snapshot is empty.")
        return (cfg, df), None
    except Exception as exc:
        return None, f"Frozen trend snapshot unavailable: {exc}"


@st.cache_data(show_spinner=False)
def trend_result(kind):
    bundle, error = snapshot()
    if error:
        return None, error
    try:
        from engine.trend import trend, router
        cfg, df = bundle
        if kind == "trades":
            return trend.apply_concurrency(trend.backtest(df, cfg), cfg), None
        ind = trend.indicators(df, cfg)
        return (cfg, df, ind, router.assess(df, None, cfg, set()),
                trend.trigger_levels(ind, cfg)), None
    except Exception as exc:
        return None, f"Local trend calculation unavailable: {exc}"


def local_trend(kind):
    value, error = trend_result(kind)
    if error:
        st.info(error)
    return value


def compact(value):
    if isinstance(value, pd.DataFrame):
        return f"DataFrame: {len(value)} rows; columns: {', '.join(map(str, value.columns))}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)
    return "n/a" if value is None else str(value)


def number(value, pattern=",.2f"):
    try:
        return format(float(value), pattern) if pd.notna(value) else "n/a"
    except (TypeError, ValueError):
        return "n/a"


def table(rows, columns=None):
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if columns is not None:
        frame = frame.reindex(columns=columns)
    if frame.empty:
        st.info("No records available.")
    else:
        st.dataframe(frame, hide_index=True, use_container_width=True)


def chart(fig, title=None, height=400):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=20, r=20, t=70, b=30),
        legend=dict(orientation="h", y=1.1, x=0),
        font=dict(color=INK), title=title,
    )
    st.plotly_chart(fig, use_container_width=True)


def kpis(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def heading(title, caption):
    st.title(title)
    st.caption(caption)


def market_page():
    heading("Market & System", "Frozen daily market data and local strategy routing; no live prices or orders.")
    bundle = local_trend("market")
    if bundle is None:
        return
    cfg, df, ind, assessment, triggers = bundle
    latest = df.iloc[-1]
    previous = df.loc[df.date <= latest.date - pd.Timedelta(days=30), "close"]
    change = latest.close / previous.iloc[-1] - 1 if len(previous) and previous.iloc[-1] else None
    kpis([
        ("Last close", number(latest.close)),
        ("30-day return", number(change, ".2%")),
        ("ER(20) / er_min", f"{number(assessment.get('er'), '.3f')} / "
         f"{number(cfg['strategy'].get('er_min'), '.3f')}"),
    ])
    st.info(f"**Regime:** {assessment.get('regime', 'n/a')}  |  **Router action:** {assessment.get('action', 'n/a')}")
    bars = df.tail(240)
    fig = go.Figure(go.Candlestick(
        x=bars.date, open=bars.open, high=bars.high, low=bars.low, close=bars.close,
        name="Daily OHLC", increasing_line_color=TEAL, decreasing_line_color=RED,
    ))
    recent = ind.loc[ind.date >= bars.date.iloc[0]]
    for idx, name in enumerate(c for c in ind.columns if str(c).startswith("ma")):
        fig.add_scatter(x=recent.date, y=recent[name], name=name,
                        line=dict(color=COLORS[idx % len(COLORS)]))
    for idx, (member, price) in enumerate(triggers.items()):
        if pd.notna(price):
            fig.add_scatter(
                x=[bars.date.iloc[0], bars.date.iloc[-1]], y=[price, price],
                mode="lines", name=f"Trigger {member}",
                line=dict(dash="dash", color=COLORS[idx % len(COLORS)]),
            )
    fig.update_layout(xaxis_rangeslider_visible=False, yaxis_title="Price")
    chart(fig, "Daily bars, member moving averages and next-entry thresholds")
    st.caption("Indicators use the strategy's lagged inputs; triggers are thresholds for the next daily entry.")
    left, right = st.columns(2)
    with left:
        st.subheader("Router assessment")
        table([{"Key": key, "Value": compact(value)} for key, value in assessment.items()])
    with right:
        st.subheader("Strategy configuration")
        fields = ["members", "er_min", "stop_atr", "risk_frac", "max_leverage"]
        table([{"Key": key, "Value": compact(cfg["strategy"].get(key))} for key in fields]
              + [{"Key": "costs", "Value": compact(cfg.get("costs"))}])


def backtest_page():
    heading("Backtest", "Local trend backtest and committed baselines, separated into train, validation and holdout.")
    trades = local_trend("trades")
    closed = pd.DataFrame()
    if trades is not None and not trades.empty:
        closed = trades.loc[trades.real.eq(True) & trades.how.ne("open")].copy()
        closed["exit_date"] = pd.to_datetime(closed.exit_date, errors="coerce")
        closed = closed.dropna(subset=["exit_date"]).sort_values("exit_date")
    if not closed.empty:
        pnl = closed.groupby("exit_date", as_index=False).pnl_usd.sum()
        pnl["Cumulative PnL (USD)"] = pnl.pnl_usd.cumsum()
        fig = px.line(pnl, x="exit_date", y="Cumulative PnL (USD)")
        bundle, _ = snapshot()
        end = max(pnl.exit_date.max(), bundle[1].date.max())
        spans = [
            ("train", "2020-01-01", "2024-01-01", BLUE),
            ("valid", "2024-01-01", "2025-10-01", AMBER),
            ("holdout", "2025-10-01", end, TEAL),
        ]
        for label, start, stop, color in spans:
            stop = min(pd.Timestamp(stop), end)
            if stop > pd.Timestamp(start):
                fig.add_vrect(x0=pd.Timestamp(start), x1=stop, fillcolor=color,
                              opacity=0.1, line_width=0, annotation_text=label,
                              annotation_position="top left")
        chart(fig, "Real, closed trend trades: cumulative PnL")
    else:
        st.info("No real, closed trend trades available.")
    baselines = result("baselines.json")
    if baselines:
        st.subheader("Trend baseline by segment")
        source = baselines.get("trend", {}).get("TREND", {})
        columns = ["segment", "trades", "win_rate_pct", "avg_ret_pct",
                   "pnl_usd", "max_dd_usd", "liquidations"]
        table([{"segment": segment, **source.get(segment, {})} for segment in SEGMENTS], columns)
        rows = [{"strategy": name, "segment": segment,
                 "pnl_usd": metrics.get(segment, {}).get("pnl_usd")}
                for name, metrics in baselines.get("range", {}).items() for segment in SEGMENTS]
        if rows:
            chart(px.bar(pd.DataFrame(rows), x="strategy", y="pnl_usd", color="segment",
                         barmode="group", category_orders={"segment": SEGMENTS}),
                  "Range strategies: baseline PnL (USD)")
    if not closed.empty:
        closed["Return on margin (%)"] = closed.ret_on_margin * 100
        chart(px.histogram(closed, x="Return on margin (%)"),
              "Real, closed trend trade returns")


def gate_rows(proposal):
    rows = []
    for gate in proposal.get("gates", []):
        if isinstance(gate, dict):
            name = gate.get("name", gate.get("gate", "Gate"))
            passed = gate.get("passed", gate.get("ok"))
            value = gate.get("value", passed)
        else:
            name, passed = gate[:2]
            value = gate[2] if len(gate) > 2 else passed
        rows.append({"Gate": name, "Result": "✅" if passed else "❌", "Value": compact(value)})
    return rows


def holdout_check(proposal):
    baseline = proposal.get("baseline_holdout") or {}
    if proposal.get("action") == "disable":
        value = baseline.get("pnl_usd")
        good = value < 0 if value is not None else None
    elif proposal.get("action") == "tune":
        metric = "pnl_usd" if proposal.get("system") == "range" else "avg_ret_pct"
        value, base = (proposal.get("holdout") or {}).get(metric), baseline.get(metric)
        good = value > base if value is not None and base is not None else None
    else:
        good = None
    return "n/a" if good is None else ("yes" if good else "no")


def session_page():
    heading("Council Session", "Recorded council messages, proposals and decisions; this view never invokes agents or tools.")
    sessions, error, missing = read_result("ablation_sessions.json")
    if error:
        st.info(error)
    if missing:
        sessions = result("ablation_sessions_mock.json")
        if sessions is not None:
            st.caption("mock data")
    if not sessions:
        st.info("No recorded sessions available.")
        return
    modes = list(dict.fromkeys(s.get("mode", s.get("summary", {}).get("mode", "unknown"))
                               for s in sessions))
    wanted = st.query_params.get("mode", "full_tools")
    mode = st.selectbox("Mode", modes, index=modes.index(wanted) if wanted in modes else 0,
                        format_func=lambda key: MODES.get(key, key))
    choices = [s for s in sessions if s.get("mode", s.get("summary", {}).get("mode")) == mode]
    try:
        initial = max(0, min(int(st.query_params.get("session", "0")), len(choices) - 1))
    except (TypeError, ValueError):
        initial = 0

    def session_label(index):
        item = choices[index]
        summary = item.get("summary", {})
        return f"{index}: {item.get('label', summary.get('label', item.get('id')))} | " \
               f"{item.get('status', summary.get('status', 'n/a'))}"

    selected = st.selectbox("Session", range(len(choices)), index=initial,
                            format_func=session_label, key=f"session_{mode}")
    st.query_params["mode"], st.query_params["session"] = mode, str(selected)
    session = choices[selected]
    summary = session.get("summary", {})
    messages, proposals = session.get("messages", []), session.get("proposals", [])
    if session.get("mock") and not missing:
        st.caption("mock data")
    tools = sum(len(m["tool_calls"]) if isinstance(m.get("tool_calls"), list)
                else (m.get("tool_calls") or 0) for m in messages)
    kpis([("Status", summary.get("status", session.get("status", "n/a"))),
          ("Rounds", summary.get("rounds", session.get("round", "n/a"))),
          ("Proposals", summary.get("proposals", len(proposals))),
          ("Recommended", sum(p.get("pre_decision") == "adopt" for p in proposals))])
    kpis([("Cost (USD)", number(summary.get("cost_usd"), ".3f")),
          ("Tokens in / out", f"{number(summary.get('tokens_in'), ',.0f')} / "
           f"{number(summary.get('tokens_out'), ',.0f')}"),
          ("LLM calls", summary.get("calls", "n/a")), ("Tool calls", tools)])
    st.subheader("Agent pipeline")
    if messages:
        pipeline = pd.DataFrame([
            {"message": f"{idx}. {m.get('role', 'unknown')}", "stage": m.get("stage", "unknown"),
             "tokens": (m.get("tokens_in") or 0) + (m.get("tokens_out") or 0),
             "model": m.get("model"), "cost": m.get("cost"),
             "tool_calls": compact(m.get("tool_calls", 0))}
            for idx, m in enumerate(messages, start=1)])
        fig = px.bar(pipeline, x="tokens", y="message", color="stage", orientation="h",
                     hover_data=["model", "cost", "tool_calls"],
                     category_orders={"message": pipeline.message.tolist()})
        fig.update_yaxes(autorange="reversed", categoryorder="array",
                         categoryarray=pipeline.message.tolist(), dtick=1, title_text="")
        fig.update_xaxes(title_text="tokens (input + output)")
        fig.update_layout(bargap=0.25, legend_title_text="")
        chart(fig, height=max(380, 24 * len(pipeline) + 120))
    st.subheader("Proposals and decisions")
    rows = []
    for proposal in proposals:
        metric = "pnl_usd" if proposal.get("system") == "range" else "avg_ret_pct"
        gates = gate_rows(proposal)
        row = {key: proposal.get(key) for key in
               ["pid", "author", "system", "strategy", "action", "pre_decision"]}
        row.update({
            "params": compact(proposal.get("params", {})), "validation metric": metric,
            "validation": proposal.get("metrics", {}).get("valid", {}).get(metric),
            "baseline": proposal.get("baseline", {}).get("valid", {}).get(metric),
            "gates passed": f"{sum(g['Result'] == '✅' for g in gates)}/{len(gates)}",
            "vetoes": ", ".join(name for name, review in proposal.get("reviews", {}).items()
                               if review.get("verdict") == "veto"),
            "judge choice": (proposal.get("judge") or {}).get("choice"),
            "holdout better than baseline": holdout_check(proposal),
            "final decision": proposal.get("decision"),
        })
        rows.append(row)
    table(rows)
    st.caption("Holdout check: disable is good if baseline holdout PnL is negative; tune must strictly "
               "improve holdout PnL for range or average return for trend. Missing metrics are n/a.")
    st.subheader("Hard gates")
    if proposals:
        index = st.selectbox("Proposal", range(len(proposals)),
                             format_func=lambda i: proposals[i].get("pid", str(i)))
        table(gate_rows(proposals[index]))
        st.caption("When no measured value was recorded, Value shows the recorded gate boolean.")
    st.subheader("Transcript")
    for idx, message in enumerate(messages):
        title = (f"R{message.get('round', 'n/a')} | {message.get('stage', 'n/a')} | "
                 f"{message.get('title', 'n/a')} | {message.get('model', 'n/a')} | "
                 f"${number(message.get('cost'), '.3f')}")
        with st.expander(title, expanded=idx < 3):
            if message.get("error"):
                st.error(message["error"])
            else:
                text = message.get("text", "")
                st.code(text if isinstance(text, str) else compact(text), language="json")


def ablation_page():
    heading("Ablation", "Committed comparisons of council modes, adoption quality and session cost.")
    ablation = result("ablation.json")
    if ablation:
        st.caption(ablation.get("definition", "Good-adoption definition unavailable."))
        frame = pd.DataFrame([{"mode": MODES.get(mode, mode), **values}
                              for mode, values in ablation.get("modes", {}).items()])
        if not frame.empty:
            table(frame, ["mode", "sessions", "proposals_tested", "recommended", "true_adoptions",
                          "false_adoptions", "false_adoption_rate", "precision", "recall", "cost_usd_mean"])
            chart(px.bar(frame, x="mode", y=["true_adoptions", "false_adoptions"],
                         color_discrete_map={"true_adoptions": TEAL, "false_adoptions": RED},
                         barmode="stack"), "True versus false adoptions")
            rates = pd.to_numeric(frame.false_adoption_rate, errors="coerce")
            fig = go.Figure(go.Bar(x=frame["mode"], y=rates, marker_color=RED))
            for mode, rate in zip(frame["mode"], rates):
                if pd.isna(rate):
                    fig.add_annotation(x=mode, y=0, text="n/a", showarrow=False, yshift=10)
            fig.update_yaxes(tickformat=".0%", title="False-adoption rate")
            chart(fig, "False-adoption rate")
            chart(px.bar(frame, x="mode", y="cost_usd_mean", error_y="cost_usd_std"),
                  "Mean session cost (USD), with standard deviation")
    proposals = result("ablation_proposals.csv")
    required = {"valid_metric", "baseline_valid_metric", "holdout_metric",
                "baseline_holdout_metric", "system", "pre_decision", "pid", "mode"}
    if proposals is not None and not proposals.empty:
        if not required.issubset(proposals.columns):
            st.info("Proposal CSV is missing columns needed for the delta scatter.")
            return
        frame = proposals.copy()
        for name in ["valid_metric", "baseline_valid_metric", "holdout_metric", "baseline_holdout_metric"]:
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
        frame["Validation delta"] = frame.valid_metric - frame.baseline_valid_metric
        frame["Holdout delta"] = frame.holdout_metric - frame.baseline_holdout_metric
        frame = frame.dropna(subset=["Validation delta", "Holdout delta"])
        if not frame.empty:
            fig = px.scatter(frame, x="Validation delta", y="Holdout delta", color="pre_decision",
                             facet_col="system", hover_data=["pid", "mode"],
                             color_discrete_map={"adopt": TEAL, "reject": RED, "redebate": AMBER})
            fig.update_xaxes(matches=None)
            fig.update_yaxes(matches=None, showticklabels=True)
            chart(fig, "Proposal metric changes relative to baseline")
            st.caption("Range deltas are PnL in USD; trend deltas are average-return percentage points.")
        else:
            st.info("No proposals have both validation and holdout deltas.")


def cost_page():
    heading("Cost & Reliability", "Historical provider reliability, reviewer outcomes and committed cost accounting.")
    retrospective = result("retrospective.json")
    if retrospective:
        r = retrospective
        token_values = [r.get("total_tokens_in"), r.get("total_tokens_out")]
        tokens = sum(token_values) if all(v is not None for v in token_values) else None
        kpis([("Sessions", r.get("sessions", {}).get("total", "n/a")),
              ("Calls", r.get("total_calls", "n/a")), ("Errors", r.get("total_errors", "n/a")),
              ("Total cost (USD)", number(r.get("total_cost_usd"), ".3f")),
              ("Total tokens", number(tokens, ",.0f"))])
        providers = [{"provider": name, "Successful": v["calls"] - v["errors"], "Failed": v["errors"]}
                     for name, v in r.get("by_provider", {}).items()]
        if providers:
            chart(px.bar(pd.DataFrame(providers), x="provider", y=["Successful", "Failed"],
                         barmode="stack", color_discrete_map={"Successful": TEAL, "Failed": RED}),
                  "Provider call outcomes")
        monthly = pd.DataFrame([{"month": month, **values}
                                for month, values in sorted(r.get("monthly", {}).items())])
        if not monthly.empty:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=monthly.month, y=monthly.cost_usd, name="Cost (USD)",
                                 marker_color=BLUE), secondary_y=True)
            fig.add_trace(go.Scatter(x=monthly.month, y=monthly.error_rate, name="Error rate",
                                     mode="lines+markers", line=dict(color=RED)), secondary_y=False)
            fig.update_yaxes(title_text="Error rate", tickformat=".0%", secondary_y=False)
            fig.update_yaxes(title_text="Cost (USD)", secondary_y=True)
            chart(fig, "Monthly error rate and cost")
        sessions = pd.DataFrame(r.get("per_session", []))
        if not sessions.empty:
            chart(px.scatter(sessions.sort_values("date"), x="date", y="cost_usd", color="status",
                             hover_data=["id", "calls", "errors"]), "Per-session cost over time")
        reviews = []
        for name, values in r.get("reviews", {}).items():
            reviews.append({"reviewer": name, "Vetoes": values["vetoes"],
                            "Failed-call passes": values["failed_call_pass"],
                            "Real passes": values["reviews"] - values["vetoes"]
                            - values["failed_call_pass"] - values.get("no_reply_pass", 0)})
        if reviews:
            chart(px.bar(pd.DataFrame(reviews), x="reviewer",
                         y=["Vetoes", "Failed-call passes", "Real passes"], barmode="group",
                         color_discrete_map={"Vetoes": RED, "Failed-call passes": AMBER,
                                             "Real passes": TEAL}), "Reviewer outcomes")
        st.caption("The original system failed open; the rebuilt system fails closed. "
                   "Real passes exclude failed-call passes and no-reply passes.")
    st.subheader("Token and cost ledger")
    ledger = result("cost_ledger.json")
    if ledger:
        table(ledger.get("rows", []), ["group", "item", "calls", "tokens_in", "tokens_out", "cost_usd"])
        if ledger.get("note"):
            st.caption(ledger["note"])


st.sidebar.title("CIC Council - Mission Control")
initial_page = st.query_params.get("page", "market")
if initial_page not in PAGES:
    initial_page = "market"
page = st.sidebar.radio("Page", list(PAGES), index=list(PAGES).index(initial_page),
                        format_func=PAGES.get, key="dashboard_page")
st.query_params["page"] = page
st.sidebar.subheader("About")
st.sidebar.write("Research prototype. Paper trading only. Recommendations only; not investment advice.")
st.sidebar.caption("Read-only and offline: frozen market data and committed results. No LLM or exchange calls.")
{"market": market_page, "backtest": backtest_page, "session": session_page,
 "ablation": ablation_page, "cost": cost_page}[page]()
