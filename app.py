"""
app.py
======
ConnectUAE Telecom Analytics Dashboard — Streamlit Application.

Features:
    - Executive View: Revenue KPIs, ARPU trends, revenue breakdowns
    - Manager View: Ticket ops, SLA, outages, zone drill-down
    - Service Tier classification display
    - IQR Anomaly Detection tables
    - Full sidebar filtering across all views
    - Professional telecom-grade color scheme
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# ── Resolve project root for imports ──
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from data_generator import generate_all_data
from data_cleaning import run_cleaning_pipeline
import kpi_engine as kpi

# ═══════════════════════════════════════════════
# Page Config & Theme
# ═══════════════════════════════════════════════

st.set_page_config(
    page_title="ConnectUAE Telecom Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Professional telecom color palette ──
COLORS = {
    "primary": "#0D1B2A",       # Deep navy
    "secondary": "#1B263B",     # Dark slate
    "accent": "#00B4D8",        # Cyan
    "accent2": "#0077B6",       # Teal blue
    "accent3": "#48CAE4",       # Light cyan
    "success": "#06D6A0",       # Green
    "warning": "#FFD166",       # Amber
    "danger": "#EF476F",        # Coral red
    "text": "#E0E1DD",          # Light grey text
    "card_bg": "#1B263B",       # Card background
    "bg": "#0D1B2A",           # Page background
}

# Plotly chart color sequence
CHART_COLORS = ["#00B4D8", "#0077B6", "#48CAE4", "#06D6A0", "#FFD166",
                "#EF476F", "#90BE6D", "#F8961E", "#577590", "#43AA8B"]

PLOTLY_TEMPLATE = "plotly_dark"

# ── Custom CSS ──
st.markdown(f"""
<style>
    /* Main background */
    .stApp {{
        background-color: {COLORS['bg']};
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: {COLORS['secondary']};
    }}

    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown label,
    section[data-testid="stSidebar"] label {{
        color: {COLORS['text']} !important;
    }}

    /* KPI Card */
    .kpi-card {{
        background: linear-gradient(135deg, {COLORS['secondary']} 0%, #243447 100%);
        border: 1px solid {COLORS['accent']}33;
        border-radius: 12px;
        padding: 20px 16px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,180,216,0.08);
        transition: transform 0.2s, box-shadow 0.2s;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,180,216,0.15);
    }}
    .kpi-label {{
        font-size: 13px;
        color: {COLORS['accent3']};
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 4px;
        font-weight: 600;
    }}
    .kpi-value {{
        font-size: 30px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 2px;
        line-height: 1.1;
    }}
    .kpi-sub {{
        font-size: 11px;
        color: {COLORS['text']}AA;
    }}

    /* Section headers */
    .section-title {{
        color: {COLORS['accent']};
        font-size: 20px;
        font-weight: 700;
        letter-spacing: 0.5px;
        padding-bottom: 8px;
        border-bottom: 2px solid {COLORS['accent']}44;
        margin-top: 24px;
        margin-bottom: 16px;
    }}

    /* Insight box */
    .insight-box {{
        background: linear-gradient(135deg, #162033 0%, #1a2a40 100%);
        border-left: 4px solid {COLORS['accent']};
        border-radius: 8px;
        padding: 16px 20px;
        color: {COLORS['text']};
        font-size: 14px;
        line-height: 1.7;
        margin-top: 12px;
    }}

    /* Dashboard title */
    .dash-title {{
        font-size: 28px;
        font-weight: 800;
        color: #FFFFFF;
        text-align: left;
        padding: 4px 0;
    }}
    .dash-subtitle {{
        font-size: 14px;
        color: {COLORS['accent3']};
        margin-top: -8px;
    }}

    /* Hide default header/footer */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}

    /* Tabs styling */
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        color: {COLORS['text']};
        font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{
        border-bottom: 3px solid {COLORS['accent']};
        color: {COLORS['accent']};
    }}

    /* Dataframe styling */
    .stDataFrame {{
        border-radius: 8px;
    }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# Data Loading (cached)
# ═══════════════════════════════════════════════

DATA_DIR = os.path.join(PROJECT_DIR, "data")


@st.cache_data(show_spinner="Loading data...")
def load_data() -> dict:
    """Load cleaned datasets. Generate and clean if not present."""
    clean_files = [
        "subscribers_clean.csv", "usage_records_clean.csv",
        "billing_clean.csv", "tickets_clean.csv", "network_outages_clean.csv",
    ]
    all_exist = all(
        os.path.exists(os.path.join(DATA_DIR, f)) for f in clean_files
    )
    if not all_exist:
        generate_all_data()
        run_cleaning_pipeline()

    subscribers = pd.read_csv(os.path.join(DATA_DIR, "subscribers_clean.csv"))
    usage = pd.read_csv(os.path.join(DATA_DIR, "usage_records_clean.csv"))
    billing = pd.read_csv(os.path.join(DATA_DIR, "billing_clean.csv"))
    tickets = pd.read_csv(os.path.join(DATA_DIR, "tickets_clean.csv"))
    outages = pd.read_csv(os.path.join(DATA_DIR, "network_outages_clean.csv"))

    # Parse dates
    subscribers["activation_date"] = pd.to_datetime(subscribers["activation_date"])
    usage["usage_date"] = pd.to_datetime(usage["usage_date"])
    billing["bill_date"] = pd.to_datetime(billing["bill_date"])
    billing["payment_date"] = pd.to_datetime(billing["payment_date"], errors="coerce")
    tickets["created_date"] = pd.to_datetime(tickets["created_date"])
    tickets["resolution_date"] = pd.to_datetime(tickets["resolution_date"], errors="coerce")
    outages["start_time"] = pd.to_datetime(outages["start_time"])
    outages["end_time"] = pd.to_datetime(outages["end_time"])

    return {
        "subscribers": subscribers,
        "usage": usage,
        "billing": billing,
        "tickets": tickets,
        "outages": outages,
    }


data = load_data()
subscribers = data["subscribers"]
usage = data["usage"]
billing = data["billing"]
tickets = data["tickets"]
outages = data["outages"]


# ═══════════════════════════════════════════════
# Sidebar Filters
# ═══════════════════════════════════════════════

with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding: 12px 0 8px 0;">
        <span style="font-size:36px;">📡</span><br>
        <span style="font-size:18px; font-weight:800; color:#FFFFFF; letter-spacing:1px;">ConnectUAE</span><br>
        <span style="font-size:11px; color:{COLORS['accent3']}; letter-spacing:2px;">TELECOM ANALYTICS</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # View Toggle
    view = st.radio(
        "Dashboard View",
        ["Executive", "Manager"],
        horizontal=True,
        index=0,
    )

    st.markdown("---")
    st.markdown(f"<p style='color:{COLORS['accent']};font-weight:700;font-size:13px;letter-spacing:1px;'>FILTERS</p>", unsafe_allow_html=True)

    # Date Range
    min_date = billing["bill_date"].min().date()
    max_date = billing["bill_date"].max().date()
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    # City
    cities = sorted(subscribers["city"].dropna().unique().tolist())
    selected_cities = st.multiselect("City", cities, default=cities)

    # Plan Type
    plan_types = sorted(subscribers["plan_type"].dropna().unique().tolist())
    selected_plan_types = st.multiselect("Plan Type", plan_types, default=plan_types)

    # Plan Name
    plan_names = sorted(subscribers["plan_name"].dropna().unique().tolist())
    selected_plan_names = st.multiselect("Plan Name", plan_names, default=plan_names)

    # Ticket Category
    ticket_cats = sorted(tickets["category"].dropna().unique().tolist())
    selected_categories = st.multiselect("Ticket Category", ticket_cats, default=ticket_cats)

    # Subscriber Status
    statuses = sorted(subscribers["status"].dropna().unique().tolist())
    selected_statuses = st.multiselect("Subscriber Status", statuses, default=statuses)

    st.markdown("---")
    st.markdown(f"<p style='color:{COLORS['text']}88;font-size:10px;text-align:center;'>Dashboard refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# Apply Filters
# ═══════════════════════════════════════════════

def apply_filters():
    """Apply sidebar filters to all datasets."""
    f_subs = subscribers[
        (subscribers["city"].isin(selected_cities)) &
        (subscribers["plan_type"].isin(selected_plan_types)) &
        (subscribers["plan_name"].isin(selected_plan_names)) &
        (subscribers["status"].isin(selected_statuses))
    ].copy()

    valid_subs = f_subs["subscriber_id"].unique()

    f_billing = billing[
        (billing["subscriber_id"].isin(valid_subs)) &
        (billing["bill_date"].dt.date >= start_date) &
        (billing["bill_date"].dt.date <= end_date)
    ].copy()

    f_usage = usage[
        (usage["subscriber_id"].isin(valid_subs)) &
        (usage["usage_date"].dt.date >= start_date) &
        (usage["usage_date"].dt.date <= end_date)
    ].copy()

    f_tickets = tickets[
        (tickets["subscriber_id"].isin(valid_subs)) &
        (tickets["created_date"].dt.date >= start_date) &
        (tickets["created_date"].dt.date <= end_date) &
        (tickets["category"].isin(selected_categories))
    ].copy()

    f_outages = outages[
        (outages["city"].isin(selected_cities)) &
        (outages["start_time"].dt.date >= start_date) &
        (outages["start_time"].dt.date <= end_date)
    ].copy()

    return f_subs, f_usage, f_billing, f_tickets, f_outages


f_subs, f_usage, f_billing, f_tickets, f_outages = apply_filters()


# ═══════════════════════════════════════════════
# Helper: KPI Card HTML
# ═══════════════════════════════════════════════

def kpi_card(label: str, value: str, sub: str = ""):
    """Render a styled KPI card."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def section_title(text: str):
    """Render section header."""
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def chart_layout(fig, height=400):
    """Apply consistent layout to Plotly figures."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], size=12),
        margin=dict(l=40, r=20, t=40, b=40),
        height=height,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text"], size=11),
        ),
        xaxis=dict(gridcolor="#1B263B", zerolinecolor="#1B263B"),
        yaxis=dict(gridcolor="#1B263B", zerolinecolor="#1B263B"),
    )
    return fig


# ═══════════════════════════════════════════════
# Dashboard Header
# ═══════════════════════════════════════════════

st.markdown(f"""
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
    <div>
        <div class="dash-title">ConnectUAE Telecom Analytics</div>
        <div class="dash-subtitle">Real-time Revenue & Operations Intelligence — {view} View</div>
    </div>
    <div style="text-align:right;">
        <span style="color:{COLORS['accent3']};font-size:12px;">
            {len(f_subs):,} subscribers &nbsp;|&nbsp; {len(f_billing):,} billing records &nbsp;|&nbsp; {len(f_tickets):,} tickets
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════
# EXECUTIVE VIEW
# ═══════════════════════════════════════════════

if view == "Executive":

    # ── KPI Cards ──
    rev = kpi.total_revenue(f_billing)
    arpu_val = kpi.arpu(f_billing, f_subs)
    retention = kpi.retention_ratio(f_subs)
    overdue = kpi.overdue_revenue(f_billing)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Revenue", f"AED {rev:,.0f}", "Filtered period")
    with c2:
        kpi_card("ARPU", f"AED {arpu_val:,.2f}", "Per active subscriber")
    with c3:
        kpi_card("Retention Rate", f"{retention:.1f}%", "Active / (Active+Churned)")
    with c4:
        overdue_pct = (overdue / max(rev, 1)) * 100
        kpi_card("Overdue Revenue", f"AED {overdue:,.0f}", f"{overdue_pct:.1f}% of total")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Charts Row 1 ──
    section_title("Revenue Analytics")
    col1, col2 = st.columns(2)

    with col1:
        # Monthly ARPU Trend
        arpu_trend = kpi.monthly_arpu_trend(f_billing, f_subs)
        if not arpu_trend.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=arpu_trend["month"],
                y=arpu_trend["arpu"],
                mode="lines+markers",
                line=dict(color=COLORS["accent"], width=3),
                marker=dict(size=8, color=COLORS["accent"]),
                fill="tozeroy",
                fillcolor="rgba(0,180,216,0.08)",
                name="ARPU",
            ))
            fig.update_layout(title="Monthly ARPU Trend")
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    with col2:
        # Revenue by Plan Type (Stacked Bar)
        rev_plan = kpi.revenue_by_plan_type(f_billing, f_subs)
        if not rev_plan.empty:
            fig = px.bar(
                rev_plan, x="month", y="revenue", color="plan_type",
                barmode="stack",
                color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
                title="Revenue by Plan Type (Monthly)",
                labels={"revenue": "Revenue (AED)", "month": "Month"},
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    # ── Charts Row 2 ──
    col3, col4 = st.columns(2)

    with col3:
        # Revenue by City (Horizontal Bar)
        city_rev = kpi.revenue_by_city(f_billing, f_subs)
        if not city_rev.empty:
            fig = go.Figure(go.Bar(
                x=city_rev["revenue"],
                y=city_rev["city"],
                orientation="h",
                marker=dict(
                    color=city_rev["revenue"],
                    colorscale=[[0, COLORS["accent2"]], [1, COLORS["accent"]]],
                ),
                text=city_rev["revenue"].apply(lambda x: f"AED {x:,.0f}"),
                textposition="auto",
            ))
            fig.update_layout(title="Revenue by City")
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    with col4:
        # Payment Status Distribution (Pie)
        pay_dist = kpi.payment_status_distribution(f_billing)
        if not pay_dist.empty:
            color_map = {
                "Paid": COLORS["success"],
                "Overdue": COLORS["danger"],
                "Partial": COLORS["warning"],
                "Pending": COLORS["accent3"],
            }
            colors = [color_map.get(s, COLORS["accent"]) for s in pay_dist["payment_status"]]
            fig = go.Figure(go.Pie(
                labels=pay_dist["payment_status"],
                values=pay_dist["count"],
                hole=0.45,
                marker=dict(colors=colors),
                textinfo="label+percent",
                textfont=dict(size=13),
            ))
            fig.update_layout(title="Payment Status Distribution")
            st.plotly_chart(chart_layout(fig, height=380), use_container_width=True)

    # ── Executive Insights ──
    section_title("Executive Insights")
    summary = kpi.generate_executive_summary(f_billing, f_subs, f_tickets, f_outages)
    st.markdown(f'<div class="insight-box">{summary}</div>', unsafe_allow_html=True)

    # ── Revenue Mix Table ──
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    col_mix, col_credit = st.columns(2)
    with col_mix:
        section_title("Revenue Mix")
        mix = kpi.revenue_mix(f_billing, f_subs)
        if not mix.empty:
            mix_display = mix.copy()
            mix_display["revenue"] = mix_display["revenue"].apply(lambda x: f"AED {x:,.0f}")
            mix_display["pct"] = mix_display["pct"].apply(lambda x: f"{x:.1f}%")
            mix_display.columns = ["Plan Type", "Revenue", "Share"]
            st.dataframe(mix_display, use_container_width=True, hide_index=True)
    with col_credit:
        section_title("Credit Adjustments")
        credit = kpi.credit_adjustment_total(f_billing)
        kpi_card("Total Credit Adjustments", f"AED {credit:,.0f}", "Period total")

    # ── Service Tier Section ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Service Tier Analysis")

    tier_col1, tier_col2, tier_col3 = st.columns(3)

    with tier_col1:
        tier_dist = kpi.tier_distribution(f_subs)
        if not tier_dist.empty:
            tier_colors = {
                "Priority 1": COLORS["accent"],
                "Priority 2": COLORS["accent2"],
                "Priority 3": COLORS["accent3"],
                "Priority 4": COLORS["warning"],
            }
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_dist["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_dist["service_tier"],
                y=tier_dist["count"],
                marker_color=colors,
                text=tier_dist["count"],
                textposition="auto",
            ))
            fig.update_layout(title="Subscriber Tier Distribution")
            st.plotly_chart(chart_layout(fig, height=350), use_container_width=True)

    with tier_col2:
        tier_bl = kpi.ticket_backlog_by_tier(f_tickets, f_subs)
        if not tier_bl.empty:
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_bl["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_bl["service_tier"],
                y=tier_bl["backlog"],
                marker_color=colors,
                text=tier_bl["backlog"],
                textposition="auto",
            ))
            fig.update_layout(title="Ticket Backlog by Tier")
            st.plotly_chart(chart_layout(fig, height=350), use_container_width=True)

    with tier_col3:
        tier_sla = kpi.sla_compliance_by_tier(f_tickets, f_subs)
        if not tier_sla.empty:
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_sla["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_sla["service_tier"],
                y=tier_sla["sla_pct"],
                marker_color=colors,
                text=tier_sla["sla_pct"].apply(lambda x: f"{x:.1f}%"),
                textposition="auto",
            ))
            fig.update_layout(title="SLA Compliance by Tier", yaxis_title="SLA %")
            st.plotly_chart(chart_layout(fig, height=350), use_container_width=True)


# ═══════════════════════════════════════════════
# MANAGER VIEW
# ═══════════════════════════════════════════════

elif view == "Manager":

    # ── KPI Cards ──
    sla = kpi.sla_compliance_rate(f_tickets)
    backlog = kpi.ticket_backlog(f_tickets)
    avg_res = kpi.avg_resolution_time(f_tickets)
    outage_min = kpi.total_outage_minutes(f_outages)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sla_color = COLORS["success"] if sla >= 80 else (COLORS["warning"] if sla >= 60 else COLORS["danger"])
        kpi_card("SLA Compliance", f"{sla:.1f}%", "Target: 48h resolution")
    with c2:
        kpi_card("Ticket Backlog", f"{backlog:,}", "Open + In Progress")
    with c3:
        kpi_card("Avg Resolution", f"{avg_res:.1f} hrs", "Resolved tickets")
    with c4:
        kpi_card("Outage Impact", f"{outage_min:,.0f} min", "Total downtime")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Operational Charts Row 1 ──
    section_title("Ticket Operations")
    col1, col2 = st.columns(2)

    with col1:
        # Daily Ticket Trend
        daily = kpi.daily_ticket_trend(f_tickets)
        if not daily.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=daily["date"],
                y=daily["ticket_count"],
                mode="lines",
                line=dict(color=COLORS["accent"], width=2),
                fill="tozeroy",
                fillcolor="rgba(0,180,216,0.07)",
                name="Tickets",
            ))
            fig.update_layout(title="Daily Ticket Volume")
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    with col2:
        # Backlog by Zone
        zone_bl = kpi.backlog_by_zone(f_tickets).head(12)
        if not zone_bl.empty:
            fig = go.Figure(go.Bar(
                x=zone_bl["backlog"],
                y=zone_bl["zone"],
                orientation="h",
                marker=dict(
                    color=zone_bl["backlog"],
                    colorscale=[[0, COLORS["accent3"]], [1, COLORS["danger"]]],
                ),
                text=zone_bl["backlog"],
                textposition="auto",
            ))
            fig.update_layout(title="Ticket Backlog by Zone (Top 12)")
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    # ── Charts Row 2 ──
    col3, col4 = st.columns(2)

    with col3:
        # SLA by Channel (Grouped Bar)
        ch_sla = kpi.sla_by_channel(f_tickets)
        if not ch_sla.empty:
            fig = go.Figure(go.Bar(
                x=ch_sla["channel"],
                y=ch_sla["sla_pct"],
                marker_color=[COLORS["accent"], COLORS["accent2"], COLORS["accent3"],
                              COLORS["success"], COLORS["warning"]][:len(ch_sla)],
                text=ch_sla["sla_pct"].apply(lambda x: f"{x:.1f}%"),
                textposition="auto",
            ))
            fig.add_hline(y=80, line_dash="dash", line_color=COLORS["danger"],
                          annotation_text="SLA Target 80%")
            fig.update_layout(title="SLA Compliance by Channel", yaxis_title="SLA %")
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    with col4:
        # Outage Minutes vs Ticket Count (Scatter)
        scatter_data = kpi.outage_vs_tickets(f_outages, f_tickets)
        if not scatter_data.empty:
            fig = px.scatter(
                scatter_data, x="outage_minutes", y="ticket_count",
                color_discrete_sequence=[COLORS["accent"]],
                title="Outage Minutes vs Ticket Count (Daily)",
                labels={"outage_minutes": "Outage Minutes", "ticket_count": "Ticket Count"},
                trendline="ols",
            )
            fig.update_traces(marker=dict(size=8, opacity=0.7))
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    # ── Additional Operational KPIs ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Operational Metrics")
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        esc = kpi.escalation_rate(f_tickets)
        kpi_card("Escalation Rate", f"{esc:.1f}%", "Of total tickets")
    with mc2:
        vol = kpi.ticket_volume(f_tickets)
        kpi_card("Total Tickets", f"{vol:,}", "Filtered period")
    with mc3:
        ratio = kpi.network_issue_ticket_ratio(f_tickets, f_outages)
        kpi_card("Network Ticket Ratio", f"{ratio:.1f}x", "Network tickets / outages")

    # ── Top Problem Zones Table ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Top Problem Zones")
    top_zones = kpi.top_problem_zones(f_tickets, top_n=15)
    if not top_zones.empty:
        display_zones = top_zones.copy()
        display_zones.columns = ["Zone", "Total Tickets", "Avg Resolution (hrs)", "Backlog"]
        st.dataframe(
            display_zones.style.background_gradient(
                cmap="YlOrRd", subset=["Total Tickets", "Backlog"]
            ),
            use_container_width=True,
            hide_index=True,
        )

    # ── Zone Drill-Down ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Zone Drill-Down")

    zones_available = sorted(f_tickets["zone"].dropna().unique().tolist())
    if zones_available:
        selected_zone = st.selectbox("Select Zone for Drill-Down", zones_available)

        zone_tickets = f_tickets[f_tickets["zone"] == selected_zone]
        zone_outages = f_outages[f_outages["zone"] == selected_zone]

        dd1, dd2, dd3 = st.columns(3)

        with dd1:
            # Category distribution
            cat_dist = zone_tickets["category"].value_counts().reset_index()
            cat_dist.columns = ["category", "count"]
            if not cat_dist.empty:
                fig = go.Figure(go.Pie(
                    labels=cat_dist["category"],
                    values=cat_dist["count"],
                    hole=0.4,
                    marker=dict(colors=CHART_COLORS[:len(cat_dist)]),
                    textinfo="label+percent",
                ))
                fig.update_layout(title=f"Ticket Categories — {selected_zone}")
                st.plotly_chart(chart_layout(fig, height=320), use_container_width=True)

        with dd2:
            # Resolution by team
            resolved_zone = zone_tickets[
                zone_tickets["status"].isin(["Resolved", "Closed"]) &
                zone_tickets["resolution_hours"].notna()
            ]
            if not resolved_zone.empty:
                team_perf = resolved_zone.groupby("assigned_team")["resolution_hours"].mean().reset_index()
                team_perf.columns = ["team", "avg_hours"]
                team_perf["avg_hours"] = team_perf["avg_hours"].round(1)
                fig = go.Figure(go.Bar(
                    x=team_perf["team"],
                    y=team_perf["avg_hours"],
                    marker_color=CHART_COLORS[:len(team_perf)],
                    text=team_perf["avg_hours"].apply(lambda x: f"{x:.1f}h"),
                    textposition="auto",
                ))
                fig.update_layout(title=f"Avg Resolution by Team — {selected_zone}")
                st.plotly_chart(chart_layout(fig, height=320), use_container_width=True)

        with dd3:
            # Recent outages
            if not zone_outages.empty:
                recent = zone_outages.sort_values("start_time", ascending=False).head(10)
                display_out = recent[["outage_id", "start_time", "duration_minutes", "severity", "cause"]].copy()
                display_out["start_time"] = display_out["start_time"].dt.strftime("%Y-%m-%d %H:%M")
                display_out.columns = ["ID", "Start", "Duration (min)", "Severity", "Cause"]
                st.markdown(f"**Recent Outages — {selected_zone}**")
                st.dataframe(display_out, use_container_width=True, hide_index=True)
            else:
                st.info(f"No outages recorded for {selected_zone} in selected period.")

    # ── Service Tier Section (Manager) ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Service Tier Analysis")

    tier_col1, tier_col2, tier_col3 = st.columns(3)
    tier_colors = {
        "Priority 1": COLORS["accent"],
        "Priority 2": COLORS["accent2"],
        "Priority 3": COLORS["accent3"],
        "Priority 4": COLORS["warning"],
    }

    with tier_col1:
        tier_dist = kpi.tier_distribution(f_subs)
        if not tier_dist.empty:
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_dist["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_dist["service_tier"],
                y=tier_dist["count"],
                marker_color=colors,
                text=tier_dist["count"],
                textposition="auto",
            ))
            fig.update_layout(title="Subscribers by Tier")
            st.plotly_chart(chart_layout(fig, height=340), use_container_width=True)

    with tier_col2:
        tier_bl = kpi.ticket_backlog_by_tier(f_tickets, f_subs)
        if not tier_bl.empty:
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_bl["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_bl["service_tier"],
                y=tier_bl["backlog"],
                marker_color=colors,
                text=tier_bl["backlog"],
                textposition="auto",
            ))
            fig.update_layout(title="Backlog by Tier")
            st.plotly_chart(chart_layout(fig, height=340), use_container_width=True)

    with tier_col3:
        tier_sla = kpi.sla_compliance_by_tier(f_tickets, f_subs)
        if not tier_sla.empty:
            colors = [tier_colors.get(t, COLORS["accent"]) for t in tier_sla["service_tier"]]
            fig = go.Figure(go.Bar(
                x=tier_sla["service_tier"],
                y=tier_sla["sla_pct"],
                marker_color=colors,
                text=tier_sla["sla_pct"].apply(lambda x: f"{x:.1f}%"),
                textposition="auto",
            ))
            fig.update_layout(title="SLA by Tier", yaxis_title="SLA %")
            st.plotly_chart(chart_layout(fig, height=340), use_container_width=True)

    # ── Anomaly Detection Section ──
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    section_title("Anomaly Detection (IQR)")

    anom_tab1, anom_tab2 = st.tabs(["Resolution Time Anomalies", "Outage Duration Anomalies"])

    with anom_tab1:
        res_anomalies = kpi.resolution_time_anomalies(f_tickets)
        if not res_anomalies.empty:
            st.markdown(f"**{len(res_anomalies)} anomalous resolution times detected**")
            display_anom = res_anomalies.copy()
            display_anom["resolution_hours"] = display_anom["resolution_hours"].round(1)
            display_anom.columns = ["Ticket ID", "Zone", "Category", "Resolution (hrs)", "Anomaly Type"]
            st.dataframe(
                display_anom.style.background_gradient(
                    cmap="Reds", subset=["Resolution (hrs)"]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No resolution time anomalies detected.")

    with anom_tab2:
        out_anomalies = kpi.outage_duration_anomalies(f_outages)
        if not out_anomalies.empty:
            st.markdown(f"**{len(out_anomalies)} anomalous outage durations detected**")
            display_out_anom = out_anomalies.copy()
            display_out_anom["duration_minutes"] = display_out_anom["duration_minutes"].round(1)
            display_out_anom.columns = ["Outage ID", "City", "Zone", "Duration (min)", "Severity", "Anomaly Type"]
            st.dataframe(
                display_out_anom.style.background_gradient(
                    cmap="Reds", subset=["Duration (min)"]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No outage duration anomalies detected.")
