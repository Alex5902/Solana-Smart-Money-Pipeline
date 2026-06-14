from __future__ import annotations

import json
import os
import socket
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh


BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")


def env_int(
    name: str,
    default: int,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default

    value = max(value, minimum)
    return min(value, maximum) if maximum is not None else value


REFRESH_SECONDS = env_int("DASHBOARD_REFRESH_SECONDS", 5)
RADAR_LIMIT = env_int("RADAR_LIMIT", 150, maximum=500)
BACKEND_TIMEOUT_SECONDS = env_int("BACKEND_TIMEOUT_SECONDS", 4)
HIGH_SCORE_THRESHOLD = 0.70


# page config
st.set_page_config(
    page_title="Solana Smart Money Radar",
    page_icon="◎",
    layout="wide",
)

st_autorefresh(interval=REFRESH_SECONDS * 1_000, key="smart-money-refresh")


# css styling
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@500;600;700&display=swap');

      :root {
        --ink: #10251f;
        --paper: #f5f0df;
        --signal: #e55732;
        --mint: #a8dfc3;
      }

      .stApp {
        color: var(--ink);
        background:
          radial-gradient(circle at 12% 12%, rgba(168, 223, 195, .72), transparent 29rem),
          radial-gradient(circle at 88% 8%, rgba(247, 183, 92, .35), transparent 24rem),
          var(--paper);
      }

      h1, h2, h3 {
        font-family: "Space Grotesk", sans-serif !important;
        letter-spacing: -.045em;
      }

      p, div, span, label {
        font-family: "DM Mono", monospace;
      }

      .hero {
        padding: 1.4rem 0 1rem;
        border-top: 2px solid var(--ink);
        border-bottom: 1px solid rgba(16, 37, 31, .35);
        margin-bottom: 1.2rem;
      }

      .kicker {
        color: var(--signal);
        font-weight: 500;
        letter-spacing: .14em;
        font-size: .78rem;
      }

      .hero h1 {
        color: var(--ink);
        font-size: clamp(2.5rem, 6vw, 5rem);
        line-height: .95;
        margin: .35rem 0;
      }

      .hero p {
        max-width: 880px;
        color: rgba(16, 37, 31, .75);
      }

      [data-testid="stMetric"] {
        background: rgba(255, 252, 240, .55);
        border: 1px solid rgba(16, 37, 31, .18);
        padding: .75rem 1rem;
      }

      [data-stale="true"] {
        opacity: 1 !important;
        filter: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# fetch json from backend
def fetch_json(
    path: str,
    allowed_error_statuses: set[int] | None = None,
) -> dict:
    request = Request(
        f"{BACKEND_URL}{path}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=BACKEND_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if allowed_error_statuses and error.code in allowed_error_statuses:
            return json.loads(error.read().decode("utf-8"))
        raise


# defensive helper; keeps bad/missing values from killing the dashboard
def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# shortens long wallet/signature strings
def compact_identifier(value: object, prefix: int = 6, suffix: int = 4) -> str:
    if value is None:
        return "unknown"

    text = str(value)
    if len(text) <= prefix + suffix + 3:
        return text

    return f"{text[:prefix]}...{text[-suffix:]}"


def format_token_deltas(value: object) -> str:
    if not isinstance(value, list):
        return ""

    formatted: list[str] = []

    for token in value:
        if not isinstance(token, dict):
            continue

        mint = str(token.get("mint") or "unknown")
        symbol = str(token.get("symbol") or "").strip()
        identifier = (
            f"{symbol}/{compact_identifier(mint)}"
            if symbol
            else compact_identifier(mint)
        )
        amount = safe_float(token.get("amount"))
        formatted.append(f"{identifier}: {amount:,.9g}")

    return ", ".join(formatted)


def format_list(value: object) -> str:
    if not isinstance(value, list):
        return ""
    return ", ".join(str(item) for item in value if item)


def format_identifier_list(value: object) -> str:
    if not isinstance(value, list):
        return ""
    return ", ".join(
        compact_identifier(item)
        for item in value
        if item
    )


def optional_score(value: object) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return None


# builds live transaction feed table
def build_transactions_frame(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        detected_at = rec.get("detected_at")

        if not detected_at and rec.get("timestamp") is not None:
            detected_at = datetime.fromtimestamp(
                safe_float(rec.get("timestamp")),
                tz=timezone.utc,
            ).isoformat()

        wallet = rec.get("wallet", "unknown")
        signature = rec.get("signature")
        is_semantic = bool(rec.get("event_type"))

        if rec.get("sol_delta") is not None:
            sol_delta = safe_float(rec.get("sol_delta"))
        elif rec.get("direction") == "incoming":
            sol_delta = safe_float(rec.get("gross_amount_sol"))
        else:
            sol_delta = -safe_float(rec.get("gross_amount_sol"))

        rows.append(
            {
                "Detected UTC": detected_at,
                "Wallet": compact_identifier(wallet),
                "Type": rec.get("event_type") or "native_transfer",
                "Intent": rec.get("intent") or "transfer",
                "Confidence": (
                    round(safe_float(rec.get("confidence")), 2)
                    if is_semantic
                    else None
                ),
                "SOL Δ": round(sol_delta, 9),
                "Token In": format_token_deltas(rec.get("token_in")),
                "Token Out": format_token_deltas(rec.get("token_out")),
                "Counterparty": (
                    compact_identifier(rec.get("counterparty"))
                    if rec.get("counterparty")
                    else ""
                ),
                "Destination": rec.get("destination_category") or "unknown",
                "Labels": format_list(rec.get("labels")),
                "Program Categories": format_list(
                    rec.get("program_categories")
                ),
                "Whale Score": optional_score(rec.get("whale_score")),
                "Intent Score": optional_score(rec.get("intent_score")),
                "Risk Score": optional_score(rec.get("risk_score")),
                "Total Score": optional_score(rec.get("total_score")),
                "Reasons": format_list(rec.get("score_reasons")),
                "Quality Flags": format_list(rec.get("quality_flags")),
                "Signature": compact_identifier(signature),
                "Source": rec.get("source", "helius_native_transfer"),
            }
        )

    frame = pd.DataFrame(rows)

    if not frame.empty:
        frame["Detected UTC"] = pd.to_datetime(
            frame["Detected UTC"],
            utc=True,
            errors="coerce",
        )
        frame = frame.sort_values(
            "Detected UTC",
            ascending=False,
            na_position="last",
        )

    return frame


# builds the evaluated wallet windows table and powers the scatter chart
def build_observations_frame(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        rows.append(
            {
                "Wallet": rec.get("wallet", "unknown"),
                "Tracking Category": (
                    "High-Intent Anomaly"
                    if bool(rec.get("is_anomaly"))
                    else "Baseline-like"
                ),
                "Detected UTC": rec.get("detected_at"),
                "Window txs": int(safe_float(rec.get("transaction_count"), 0)),
                "Interval variance (s²)": round(
                    safe_float(rec.get("interval_variance")),
                    4,
                ),
                "Sizing CV": round(safe_float(rec.get("sizing_cv")), 4),
                "Net velocity (SOL/s)": round(
                    safe_float(rec.get("net_capital_velocity")),
                    6,
                ),
                "Anomaly score": round(safe_float(rec.get("anomaly_score")), 6),
                "Label": rec.get("label", "baseline"),
            }
        )

    frame = pd.DataFrame(rows)

    if not frame.empty:
        frame["Detected UTC"] = pd.to_datetime(
            frame["Detected UTC"],
            utc=True,
            errors="coerce",
        )
        frame = frame.dropna(subset=["Detected UTC"])
        frame = frame.sort_values("Detected UTC", ascending=False)

    return frame


def build_alerts_frame(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        rows.append(
            {
                "Alert ID": rec.get("alert_id") or rec.get("id"),
                "Wallet": compact_identifier(rec.get("wallet", "unknown")),
                "Alert Type": rec.get("alert_type") or "ml_anomaly",
                "Severity": rec.get("severity") or "n/a",
                "Label": rec.get("label", "High-Intent Anomaly"),
                "Intent": rec.get("intent") or "unknown",
                "Destination": (
                    rec.get("destination_category") or "unknown"
                ),
                "Score": optional_score(
                    rec.get("score", rec.get("anomaly_score"))
                ),
                "Confidence": optional_score(rec.get("confidence")),
                "Reasons": (
                    format_list(rec.get("reasons"))
                    or "Isolation Forest wallet-window anomaly"
                ),
                "Detected UTC": rec.get("detected_at"),
                "Window txs": int(safe_float(rec.get("transaction_count"), 0)),
                "Interval variance (s²)": round(
                    safe_float(rec.get("interval_variance")),
                    4,
                ),
                "Sizing CV": round(safe_float(rec.get("sizing_cv")), 4),
                "Net velocity (SOL/s)": round(
                    safe_float(rec.get("net_capital_velocity")),
                    6,
                ),
                "Anomaly score": (
                    optional_score(rec.get("anomaly_score"))
                ),
            }
        )

    frame = pd.DataFrame(rows)

    if not frame.empty:
        frame["Detected UTC"] = pd.to_datetime(
            frame["Detected UTC"],
            utc=True,
            errors="coerce",
        )
        frame = frame.dropna(subset=["Detected UTC"])
        frame = frame.sort_values("Detected UTC", ascending=True)

    return frame


def build_wallet_profiles_frame(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        last_seen = rec.get("last_seen")
        if last_seen is not None:
            try:
                last_seen = datetime.fromtimestamp(
                    safe_float(last_seen),
                    tz=timezone.utc,
                ).isoformat()
            except (OSError, OverflowError, ValueError):
                last_seen = None

        rows.append(
            {
                "Wallet": compact_identifier(rec.get("wallet", "unknown")),
                "Profile Score": round(
                    safe_float(rec.get("profile_score")),
                    3,
                ),
                "Events": int(safe_float(rec.get("event_count"))),
                "Buys": int(safe_float(rec.get("buy_count"))),
                "Sells": int(safe_float(rec.get("sell_count"))),
                "DEX Events": int(safe_float(rec.get("dex_event_count"))),
                "CEX Events": int(safe_float(rec.get("cex_event_count"))),
                "Max SOL Δ": round(
                    safe_float(rec.get("max_abs_sol_delta")),
                    6,
                ),
                "Avg Total Score": round(
                    safe_float(rec.get("avg_total_score")),
                    3,
                ),
                "Top Tokens": format_identifier_list(
                    rec.get("top_tokens")
                ),
                "Top Labels": format_list(rec.get("top_labels")),
                "Last Seen": last_seen,
                "Reasons": format_list(rec.get("profile_reasons")),
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Last Seen"] = pd.to_datetime(
            frame["Last Seen"],
            utc=True,
            errors="coerce",
        )
        frame = frame.sort_values(
            ["Profile Score", "Last Seen"],
            ascending=[False, False],
        )

    return frame


def build_token_positions_frame(
    records: list[dict],
    score_field: str,
) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        score = safe_float(rec.get(score_field))
        if score <= 0:
            continue

        mint = str(rec.get("mint") or "unknown")
        symbol = str(rec.get("symbol") or "").strip()
        token_label = (
            f"{symbol}/{compact_identifier(mint)}"
            if symbol
            else compact_identifier(mint)
        )
        last_seen = rec.get("last_seen")
        if last_seen is not None:
            try:
                last_seen = datetime.fromtimestamp(
                    safe_float(last_seen),
                    tz=timezone.utc,
                ).isoformat()
            except (OSError, OverflowError, ValueError):
                last_seen = None

        rows.append(
            {
                "Wallet": compact_identifier(rec.get("wallet", "unknown")),
                "Token/Mint": token_label,
                "Score": round(score, 3),
                "Buy Events": int(safe_float(rec.get("buy_events"))),
                "Sell Events": int(safe_float(rec.get("sell_events"))),
                "Net Token Amount": safe_float(
                    rec.get("net_token_amount")
                ),
                "SOL Spent Estimate": round(
                    safe_float(rec.get("sol_spent_estimate")),
                    6,
                ),
                "SOL Received Estimate": round(
                    safe_float(rec.get("sol_received_estimate")),
                    6,
                ),
                "Last Seen": last_seen,
                "Reasons": format_list(rec.get("position_reasons")),
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Last Seen"] = pd.to_datetime(
            frame["Last Seen"],
            utc=True,
            errors="coerce",
        )
        frame = frame.sort_values(
            ["Score", "Last Seen"],
            ascending=[False, False],
        )

    return frame


def build_edge_frame(records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for rec in records:
        rows.append(
            {
                "Wallet": compact_identifier(rec.get("wallet", "unknown")),
                "Edge Score": round(
                    safe_float(rec.get("edge_score")),
                    3,
                ),
                "Events Evaluated": int(
                    safe_float(rec.get("events_evaluated"))
                ),
                "Events With Price": int(
                    safe_float(rec.get("events_with_price"))
                ),
                "Buy Win Rate": optional_score(
                    rec.get("buy_win_rate")
                ),
                "Sell Win Rate": optional_score(
                    rec.get("sell_win_rate")
                ),
                "Avg Buy Forward Return": optional_score(
                    rec.get("avg_buy_forward_return")
                ),
                "Avg Sell Avoided Return": optional_score(
                    rec.get("avg_sell_avoided_return")
                ),
                "Reasons": format_list(rec.get("edge_reasons")),
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(
            ["Edge Score", "Events With Price"],
            ascending=[False, False],
        )
    return frame


st.markdown(
    """
    <section class="hero">
      <div class="kicker">LIVE / SOLANA FLOW INTELLIGENCE</div>
      <h1>Smart Money Radar</h1>
      <p>
        Raw Solana transaction activity, evaluated wallet behavior, and anomaly alerts
        shown as three separate layers: live feed, behavioral radar, and signal history.
      </p>
    </section>
    """,
    unsafe_allow_html=True,
)


try:
    health = fetch_json("/health", allowed_error_statuses={503})
    radar_data = fetch_json(f"/radar?limit={RADAR_LIMIT}")
    wallet_data = fetch_json("/wallets?limit=100")
    accumulation_data = fetch_json("/accumulation?limit=100")
    distribution_data = fetch_json("/distribution?limit=100")
    edge_data = fetch_json("/edge?limit=100")

    raw_transactions = radar_data.get("transactions", [])
    raw_observations = radar_data.get("observations", [])
    raw_alerts = radar_data.get("alerts", [])
    raw_wallets = wallet_data.get("wallets", [])
    raw_accumulation = accumulation_data.get("positions", [])
    raw_distribution = distribution_data.get("positions", [])
    raw_edge = edge_data.get("wallets", [])

    transactions_df = build_transactions_frame(raw_transactions)
    observations_df = build_observations_frame(raw_observations)
    alerts_df = build_alerts_frame(raw_alerts)
    wallet_profiles_df = build_wallet_profiles_frame(raw_wallets)
    accumulation_df = build_token_positions_frame(
        raw_accumulation,
        "accumulation_score",
    )
    distribution_df = build_token_positions_frame(
        raw_distribution,
        "distribution_score",
    )
    edge_df = build_edge_frame(raw_edge)
    ml_alerts_df = (
        alerts_df[alerts_df["Alert Type"] == "ml_anomaly"].copy()
        if not alerts_df.empty
        else alerts_df.copy()
    )

    latest_transaction = (
        transactions_df["Detected UTC"].max().isoformat()
        if not transactions_df.empty
        else "Waiting for raw transactions"
    )

    latest_detection = (
        observations_df["Detected UTC"].max().isoformat()
        if not observations_df.empty
        else "Waiting for evaluated wallet windows"
    )

    flagged_quality_rows = sum(
        bool(record.get("quality_flags"))
        for record in raw_transactions
    )

    metric_columns = st.columns(6)
    metric_columns[0].metric("Live transactions", len(transactions_df))
    metric_columns[1].metric("Active alert events", len(alerts_df))
    metric_columns[2].metric("Redis", health.get("redis", "unknown"))
    metric_columns[3].metric("Model", health.get("model", "unknown"))
    metric_columns[4].metric("Evaluated windows", len(observations_df))
    metric_columns[5].metric(
        "Flagged Data Quality Rows",
        flagged_quality_rows,
    )

    if health.get("status") != "healthy":
        st.warning(
            "Backend is degraded. "
            f"Redis: {health.get('redis', 'unknown')}; "
            f"model: {health.get('model', 'unknown')}; "
            "webhook secret configured: "
            f"{health.get('webhook_secret_configured', False)}."
        )

    if not transactions_df.empty:
        probable_buys = int(
            (transactions_df["Intent"] == "probable_buy").sum()
        )
        probable_sells = int(
            (transactions_df["Intent"] == "probable_sell").sum()
        )
        total_scores = pd.to_numeric(
            transactions_df["Total Score"],
            errors="coerce",
        ).fillna(0.0)
        high_score_events = int(
            (total_scores >= HIGH_SCORE_THRESHOLD).sum()
        )

        intent_columns = st.columns(3)
        intent_columns[0].metric("High-score events", high_score_events)
        intent_columns[1].metric("Probable buys", probable_buys)
        intent_columns[2].metric("Probable sells", probable_sells)

    if not alerts_df.empty:
        alert_type_counts = alerts_df["Alert Type"].value_counts()
        rule_metric_columns = st.columns(4)
        rule_metric_columns[0].metric(
            "Accumulation alerts",
            int(alert_type_counts.get("probable_accumulation", 0)),
        )
        rule_metric_columns[1].metric(
            "Distribution alerts",
            int(alert_type_counts.get("probable_distribution", 0)),
        )
        rule_metric_columns[2].metric(
            "CEX risk alerts",
            int(alert_type_counts.get("cex_deposit_risk", 0)),
        )
        rule_metric_columns[3].metric(
            "Large activity alerts",
            int(alert_type_counts.get("large_wallet_activity", 0)),
        )

    st.markdown("---")
    st.subheader("Live Transaction Feed")
    st.caption("Token-aware semantic activity when available, with legacy native-transfer compatibility.")

    if not transactions_df.empty:
        st.dataframe(
            transactions_df,
            use_container_width=True,
            hide_index=True,
        )

        flagged_transactions_df = transactions_df[
            transactions_df["Quality Flags"].fillna("").ne("")
        ]
        if not flagged_transactions_df.empty:
            st.warning(
                f"{len(flagged_transactions_df)} recent transaction "
                "record(s) have data-quality flags."
            )
            with st.expander("Recent flagged data-quality records"):
                st.dataframe(
                    flagged_transactions_df[
                        [
                            "Detected UTC",
                            "Wallet",
                            "Type",
                            "Intent",
                            "Quality Flags",
                            "Signature",
                            "Source",
                        ]
                    ].head(25),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("No raw transaction events yet. Send a webhook payload and this table should move immediately.")

    st.markdown("---")
    st.subheader("Wallet Memory")
    st.caption(
        "Persistent behavior profiles derived only from observed semantic events."
    )

    if not wallet_profiles_df.empty:
        st.dataframe(
            wallet_profiles_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No wallet profiles yet. Profiles appear after semantic events are received.")

    st.markdown("---")
    st.subheader("Accumulation Candidates")
    st.caption(
        "Repeated observed token inflows and associated SOL spend estimates."
    )

    if not accumulation_df.empty:
        st.dataframe(
            accumulation_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No accumulation candidates yet.")

    st.markdown("---")
    st.subheader("Distribution Candidates")
    st.caption(
        "Repeated observed token outflows and associated SOL receipt estimates."
    )

    if not distribution_df.empty:
        st.dataframe(
            distribution_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No distribution candidates yet.")

    st.markdown("---")
    st.subheader("Historical Edge Scores")

    has_local_price_evidence = (
        not edge_df.empty
        and int(edge_df["Events With Price"].sum()) > 0
    )
    if not has_local_price_evidence:
        st.caption(
            "Historical edge scoring requires local CSV price files in "
            "data/token_prices/ named <mint>.csv."
        )

    if not edge_df.empty:
        st.dataframe(
            edge_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No historical edge summaries have been computed yet.")

    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Variance × Velocity Radar")

        if not observations_df.empty:
            base_scatter = (
                alt.Chart(observations_df)
                .mark_circle(size=90, opacity=0.78)
                .encode(
                    x=alt.X(
                        "Interval variance (s²):Q",
                        title="Interval variance (s²)",
                    ),
                    y=alt.Y(
                        "Net velocity (SOL/s):Q",
                        title="Net velocity (SOL/s)",
                    ),
                    color=alt.Color(
                        "Tracking Category:N",
                        title="Category",
                    ),
                    tooltip=[
                        "Wallet:N",
                        "Tracking Category:N",
                        "Detected UTC:T",
                        "Window txs:Q",
                        "Interval variance (s²):Q",
                        "Sizing CV:Q",
                        "Net velocity (SOL/s):Q",
                        "Anomaly score:Q",
                    ],
                )
                .properties(height=420)
            )

            if not ml_alerts_df.empty:
                alert_overlay = (
                    alt.Chart(ml_alerts_df)
                    .mark_circle(size=190, opacity=1.0, strokeWidth=2)
                    .encode(
                        x=alt.X("Interval variance (s²):Q"),
                        y=alt.Y("Net velocity (SOL/s):Q"),
                        tooltip=[
                            "Wallet:N",
                            "Label:N",
                            "Detected UTC:T",
                            "Anomaly score:Q",
                            "Window txs:Q",
                            "Interval variance (s²):Q",
                            "Net velocity (SOL/s):Q",
                        ],
                    )
                )

                scatter_chart = alt.layer(base_scatter, alert_overlay)
            else:
                scatter_chart = base_scatter

            st.altair_chart(scatter_chart, use_container_width=True)
        else:
            st.info("No evaluated wallet windows yet. A wallet needs at least 3 transactions before it can appear here.")

    with chart_col2:
        st.subheader("Smart Money Alert History")

        if not ml_alerts_df.empty:
            alert_base = alt.Chart(ml_alerts_df).encode(
                x=alt.X("Detected UTC:T", title="Detected UTC"),
                y=alt.Y("Anomaly score:Q", title="Anomaly score"),
                tooltip=[
                    "Wallet:N",
                    "Label:N",
                    "Detected UTC:T",
                    "Anomaly score:Q",
                    "Window txs:Q",
                    "Interval variance (s²):Q",
                    "Net velocity (SOL/s):Q",
                ],
            )

            alert_chart = (
                alert_base.mark_line()
                + alert_base.mark_circle(size=110, opacity=0.95)
            ).properties(height=420)

            st.altair_chart(alert_chart, use_container_width=True)
        else:
            st.info("No Isolation Forest anomaly alerts yet.")

    st.markdown("---")
    st.subheader("Smart Money Alerts")

    if not alerts_df.empty:
        visible_alerts = alerts_df.sort_values(
            "Detected UTC",
            ascending=False,
        )[
            [
                "Alert Type",
                "Severity",
                "Wallet",
                "Intent",
                "Destination",
                "Score",
                "Confidence",
                "Reasons",
                "Detected UTC",
            ]
        ]

        st.dataframe(
            visible_alerts,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No anomaly alerts yet.")

    with st.expander("Recent evaluated wallet windows"):
        if not observations_df.empty:
            st.dataframe(
                observations_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No evaluated observations available.")

    refreshed_at = datetime.now(tz=timezone.utc).isoformat(timespec="seconds")
    st.caption(
        f"Backend: {BACKEND_URL} | Last refresh: {refreshed_at} | "
        f"Latest raw transaction: {latest_transaction} | "
        f"Latest evaluated window: {latest_detection}"
    )

except HTTPError as error:
    st.error(
        f"Backend returned HTTP {error.code}. "
        f"Check API health at {BACKEND_URL}/health."
    )
except (URLError, TimeoutError, socket.timeout) as error:
    st.error(f"Dashboard cannot reach {BACKEND_URL}: {error}")
except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
    st.error(f"Backend returned an unexpected response: {error}")
