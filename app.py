import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re
import os

st.set_page_config(page_title="Conversion Path Tactical Planning Assistant", layout="wide")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "synthetic_client_campaign_data.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])

    def parse_numeric(val):
        if pd.isna(val):
            return np.nan
        s = str(val).replace("$", "").replace("%", "").replace("x", "")
        try:
            return float(s)
        except ValueError:
            return np.nan

    df["metric_value_num"] = df["metric_value"].apply(parse_numeric)
    df["realized_value_num"] = df["realized_metric_value"].apply(parse_numeric)
    df["is_win"] = df["goal_status"].isin(["Exceeded", "Met"])
    return df

df = load_data()

VERTICALS = sorted(df["industry_vertical"].unique())
OBJECTIVES = sorted(df["campaign_objective"].unique())
TIMEFRAMES = ["2-4 Weeks", "5-8 Weeks", "9-13 Weeks", "14+ Weeks"]
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
DMAS = ["Any Market"] + sorted(df["dma"].unique())
CHANNELS = sorted(df["channel"].unique())

OBJECTIVE_METRICS = {
    obj: sorted(df[df["campaign_objective"] == obj]["metric_type"].unique())
    for obj in OBJECTIVES
}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 Conversion Path Tactical Planning Assistant")
st.caption(
    "Analyzes historical Goodway conversion performance and recommends an initial "
    "tactical media plan based on your inputs. Human review required before any "
    "recommendation becomes part of a client plan."
)

# ---------------------------------------------------------------------------
# Step 2: Planning Inputs
# ---------------------------------------------------------------------------
st.header("1. Planning Inputs")

col1, col2, col3 = st.columns(3)
with col1:
    budget = st.number_input("Budget ($)", min_value=1000, max_value=2_000_000, value=50000, step=1000)
    geography = st.selectbox("Geography", DMAS)
with col2:
    timeframe = st.selectbox("Timeframe", TIMEFRAMES)
    season = st.selectbox("Planned Season (optional, for seasonal insight)", ["Any"] + SEASONS)
with col3:
    vertical = st.selectbox("Industry Vertical", VERTICALS)
    objective = st.selectbox("Campaign Objective", OBJECTIVES)

col4, col5 = st.columns(2)
with col4:
    preferred_channels = st.multiselect(
        "Preferred Channels (optional — leave blank to consider all)", CHANNELS
    )
with col5:
    performance_goal = st.selectbox("Performance Goal", OBJECTIVE_METRICS[objective])

generate = st.button("🔍 Generate Recommendation", type="primary")

st.divider()

# ---------------------------------------------------------------------------
# Steps 3-5: Data Retrieval, AI Analysis, Recommendation Generation
# ---------------------------------------------------------------------------
CONF_HIGH, CONF_MED = 25, 10


def confidence_tier(n):
    if n >= CONF_HIGH:
        return "High"
    elif n >= CONF_MED:
        return "Medium"
    else:
        return "Low"


def build_recommendation():
    # Primary hard filters: vertical + objective + performance goal (metric_type)
    base = df[
        (df["industry_vertical"] == vertical)
        & (df["campaign_objective"] == objective)
        & (df["metric_type"] == performance_goal)
    ].copy()

    base_n = base["flight_id"].nunique()

    # Geography: soft filter — only apply if enough sample remains, else fall back to portfolio
    geo_note = None
    working = base
    if geography != "Any Market":
        geo_slice = base[base["dma"] == geography]
        if geo_slice["flight_id"].nunique() >= CONF_MED:
            working = geo_slice
            geo_note = f"Filtered to {geography} ({geo_slice['flight_id'].nunique()} matching flights)."
        else:
            geo_note = (
                f"Not enough {geography}-specific history "
                f"({geo_slice['flight_id'].nunique()} flights) — showing portfolio-wide results for "
                f"{vertical} / {objective} instead."
            )

    # Preferred channels: restrict candidate set if specified
    candidate_channels = preferred_channels if preferred_channels else CHANNELS

    channel_stats = (
        working[working["channel"].isin(candidate_channels)]
        .groupby("channel")
        .agg(
            n=("flight_id", "nunique"),
            win_rate=("is_win", "mean"),
            avg_realized=("realized_value_num", "mean"),
            avg_target=("metric_value_num", "mean"),
            avg_budget_share=("channel_budget_pct", "mean"),
        )
        .reset_index()
    )
    channel_stats = channel_stats[channel_stats["n"] >= 3]  # drop channels with near-zero evidence

    if channel_stats.empty:
        return None, base_n, geo_note

    # Score channels by win_rate weighted toward channels with more supporting evidence
    channel_stats["evidence_weight"] = np.minimum(channel_stats["n"] / CONF_HIGH, 1.0)
    channel_stats["score"] = channel_stats["win_rate"] * (0.5 + 0.5 * channel_stats["evidence_weight"])
    channel_stats = channel_stats.sort_values("score", ascending=False)

    top = channel_stats.head(4).copy()
    top["mix_pct"] = top["avg_budget_share"] / top["avg_budget_share"].sum()
    top["allocated_budget"] = (top["mix_pct"] * budget).round(0)

    # Seasonal callout
    seasonal_note = None
    if season != "Any":
        seas_slice = df[
            (df["industry_vertical"] == vertical) & (df["season"] == season)
        ]
        if seas_slice["flight_id"].nunique() >= CONF_MED:
            seas_win_rate = seas_slice["is_win"].mean()
            portfolio_vert_win_rate = df[df["industry_vertical"] == vertical]["is_win"].mean()
            delta = seas_win_rate - portfolio_vert_win_rate
            direction = "outperform" if delta > 0.03 else ("underperform" if delta < -0.03 else "perform in line with")
            seasonal_note = (
                f"{vertical} campaigns launched in {season} historically {direction} the vertical's "
                f"overall average ({seas_win_rate:.0%} vs {portfolio_vert_win_rate:.0%} win rate, "
                f"based on {seas_slice['flight_id'].nunique()} historical flights)."
            )

    return top, base_n, geo_note, seasonal_note


if generate:
    result = build_recommendation()
    if result[0] is None:
        st.warning(
            "Not enough historical data matches these exact inputs to generate a reliable "
            "recommendation. Try broadening the Performance Goal or Preferred Channels."
        )
    else:
        top, base_n, geo_note, seasonal_note = result
        conf = confidence_tier(base_n)
        conf_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[conf]

        st.header("2. Recommendation")

        # --- Executive Summary ---
        st.subheader("Executive Summary")
        best_channel = top.iloc[0]
        st.markdown(
            f"Based on **{base_n} similar historical campaigns** in **{vertical} / {objective}** "
            f"targeting **{performance_goal}**, the recommended approach leads with "
            f"**{best_channel['channel']}**, which won (met or exceeded goal) in "
            f"**{best_channel['win_rate']:.0%}** of comparable flights. "
            f"Confidence: {conf_color} **{conf}** ({base_n} supporting flights)."
        )
        if geo_note:
            st.caption(f"📍 {geo_note}")
        if seasonal_note:
            st.info(f"🗓️ **Seasonal insight:** {seasonal_note}")

        # --- Suggested Channel Mix + Budget Allocation ---
        st.subheader("Suggested Channel Mix & Budget Allocation")
        c1, c2 = st.columns([1, 1])
        with c1:
            fig = px.pie(top, names="channel", values="mix_pct", hole=0.45)
            fig.update_traces(textinfo="label+percent")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            display_tbl = top[["channel", "mix_pct", "allocated_budget", "win_rate", "n"]].copy()
            display_tbl["mix_pct"] = (display_tbl["mix_pct"] * 100).round(1).astype(str) + "%"
            display_tbl["allocated_budget"] = display_tbl["allocated_budget"].apply(lambda x: f"${x:,.0f}")
            display_tbl["win_rate"] = (display_tbl["win_rate"] * 100).round(0).astype(str) + "%"
            display_tbl.columns = ["Channel", "Mix %", "Allocated Budget", "Historical Win Rate", "Sample Size (n)"]
            st.dataframe(display_tbl, hide_index=True, use_container_width=True)

        # --- Editable plan (Step 6: Planner Review) ---
        st.subheader("Planner Review — Adjust Allocations")
        st.caption("Adjust channel mix below. Values are re-normalized to total 100% of budget.")
        adjusted = {}
        cols = st.columns(len(top))
        for i, (_, row) in enumerate(top.iterrows()):
            with cols[i]:
                adjusted[row["channel"]] = st.slider(
                    row["channel"], 0, 100, int(round(row["mix_pct"] * 100)), key=f"slider_{row['channel']}"
                )
        total_pct = sum(adjusted.values())
        if total_pct > 0:
            st.write("**Final adjusted allocation:**")
            final_rows = []
            for ch, pct in adjusted.items():
                norm_pct = pct / total_pct
                final_rows.append({"Channel": ch, "Final Mix %": f"{norm_pct:.1%}", "Final Budget": f"${norm_pct * budget:,.0f}"})
            st.dataframe(pd.DataFrame(final_rows), hide_index=True, use_container_width=True)

        # --- Historical Evidence ---
        st.subheader("Historical Evidence")
        for _, row in top.iterrows():
            st.markdown(
                f"- **{row['channel']}**: {row['n']} similar campaigns, "
                f"**{row['win_rate']:.0%} win rate** against a {performance_goal.lower()} of "
                f"~{row['avg_target']:.2f}, averaging **{row['avg_realized']:.2f}** actual result."
            )

        # --- Risks ---
        st.subheader("Risks")
        risks = []
        if base_n < CONF_HIGH:
            risks.append(f"Limited historical sample size ({base_n} flights) — treat allocations directionally, not precisely.")
        if geo_note and "Not enough" in geo_note:
            risks.append("Geography-specific data was insufficient; recommendation reflects portfolio-wide history instead.")
        low_n_channels = top[top["n"] < CONF_MED]["channel"].tolist()
        if low_n_channels:
            risks.append(f"Thin evidence for: {', '.join(low_n_channels)} — validate with a smaller test budget first.")
        risks.append("Historical performance reflects association, not a controlled incrementality test.")
        for r in risks:
            st.markdown(f"- ⚠️ {r}")

        # --- Export ---
        st.subheader("Export")
        export_df = top[["channel", "mix_pct", "allocated_budget", "win_rate", "n"]].copy()
        export_df.columns = ["channel", "mix_pct", "allocated_budget", "historical_win_rate", "sample_size"]
        st.download_button(
            "⬇️ Download Recommended Plan (CSV)",
            export_df.to_csv(index=False),
            file_name="tactical_plan_recommendation.csv",
            mime="text/csv",
        )

else:
    st.info("Set your planning inputs above and click **Generate Recommendation** to see historical-performance-based guidance.")

st.divider()
st.caption(
    "⚠️ AI-generated recommendations require human review before becoming part of a client plan. "
    "This assistant never commits budget, places media buys, or overrides business, vendor, or inventory constraints."
)
