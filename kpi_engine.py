"""
kpi_engine.py
=============
Reusable KPI computation engine for ConnectUAE Telecom Analytics Dashboard.

Two KPI groups:
    1. Executive KPIs  — revenue, ARPU, retention, overdue
    2. Operational KPIs — tickets, SLA, outages

All functions accept pre-filtered DataFrames so that dashboard sidebar
filters are automatically respected.

Bonus: IQR-based anomaly detection for resolution times and outage minutes.
"""

import numpy as np
import pandas as pd
from datetime import datetime

TODAY = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)


# ═══════════════════════════════════════════════
# EXECUTIVE KPIs
# ═══════════════════════════════════════════════

def total_revenue(billing: pd.DataFrame) -> float:
    """Sum of all billed amounts (AED)."""
    return float(billing["amount_aed"].sum())


def arpu(billing: pd.DataFrame, subscribers: pd.DataFrame) -> float:
    """Average Revenue Per User = Total Revenue / Active Subscribers."""
    active = subscribers[subscribers["status"] == "Active"]
    n_active = len(active)
    if n_active == 0:
        return 0.0
    return round(total_revenue(billing) / n_active, 2)


def revenue_mix(billing: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Revenue breakdown by plan type."""
    merged = billing.merge(
        subscribers[["subscriber_id", "plan_type"]],
        on="subscriber_id", how="left"
    )
    mix = merged.groupby("plan_type")["amount_aed"].sum().reset_index()
    mix.columns = ["plan_type", "revenue"]
    mix["pct"] = (mix["revenue"] / mix["revenue"].sum() * 100).round(1)
    return mix


def retention_ratio(subscribers: pd.DataFrame) -> float:
    """Retention = Active / (Active + Churned) * 100."""
    active = (subscribers["status"] == "Active").sum()
    churned = (subscribers["status"] == "Churned").sum()
    if (active + churned) == 0:
        return 0.0
    return round(active / (active + churned) * 100, 2)


def overdue_revenue(billing: pd.DataFrame) -> float:
    """Total revenue at risk from overdue invoices."""
    return float(billing[billing["payment_status"] == "Overdue"]["amount_aed"].sum())


def revenue_by_city(billing: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Revenue grouped by city."""
    merged = billing.merge(
        subscribers[["subscriber_id", "city"]],
        on="subscriber_id", how="left"
    )
    city_rev = merged.groupby("city")["amount_aed"].sum().sort_values(ascending=True).reset_index()
    city_rev.columns = ["city", "revenue"]
    return city_rev


def credit_adjustment_total(billing: pd.DataFrame) -> float:
    """Sum of all credit adjustments (AED)."""
    if "credit_adjustment_aed" in billing.columns:
        return float(billing["credit_adjustment_aed"].sum())
    return 0.0


def monthly_arpu_trend(billing: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Monthly ARPU trend over the billing window."""
    billing = billing.copy()
    billing["month"] = billing["bill_date"].dt.to_period("M").astype(str)
    monthly_rev = billing.groupby("month")["amount_aed"].sum()

    active_count = (subscribers["status"] == "Active").sum()
    if active_count == 0:
        active_count = 1

    trend = monthly_rev.reset_index()
    trend.columns = ["month", "revenue"]
    trend["arpu"] = (trend["revenue"] / active_count).round(2)
    return trend.sort_values("month")


def payment_status_distribution(billing: pd.DataFrame) -> pd.DataFrame:
    """Count of bills by payment status."""
    dist = billing["payment_status"].value_counts().reset_index()
    dist.columns = ["payment_status", "count"]
    return dist


def revenue_by_plan_type(billing: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue by plan type (for stacked bar)."""
    merged = billing.merge(
        subscribers[["subscriber_id", "plan_type"]],
        on="subscriber_id", how="left"
    )
    merged["month"] = merged["bill_date"].dt.to_period("M").astype(str)
    pivot = merged.groupby(["month", "plan_type"])["amount_aed"].sum().reset_index()
    pivot.columns = ["month", "plan_type", "revenue"]
    return pivot.sort_values("month")


# ═══════════════════════════════════════════════
# OPERATIONAL KPIs
# ═══════════════════════════════════════════════

def ticket_volume(tickets: pd.DataFrame) -> int:
    """Total number of tickets."""
    return len(tickets)


def sla_compliance_rate(tickets: pd.DataFrame, sla_hours: float = 48.0) -> float:
    """
    Percentage of resolved/closed tickets resolved within SLA.
    Default SLA target = 48 hours.
    """
    resolved = tickets[tickets["status"].isin(["Resolved", "Closed"])]
    if len(resolved) == 0:
        return 0.0
    within_sla = (resolved["resolution_hours"] <= sla_hours).sum()
    return round(within_sla / len(resolved) * 100, 2)


def avg_resolution_time(tickets: pd.DataFrame) -> float:
    """Average resolution time in hours for resolved tickets."""
    resolved = tickets[tickets["status"].isin(["Resolved", "Closed"])]
    if len(resolved) == 0:
        return 0.0
    return round(resolved["resolution_hours"].mean(), 2)


def ticket_backlog(tickets: pd.DataFrame) -> int:
    """Count of open + in-progress tickets."""
    return int(tickets[tickets["status"].isin(["Open", "In Progress"])].shape[0])


def escalation_rate(tickets: pd.DataFrame) -> float:
    """Percentage of tickets that are escalated."""
    if len(tickets) == 0:
        return 0.0
    escalated = (tickets["status"] == "Escalated").sum()
    return round(escalated / len(tickets) * 100, 2)


def total_outage_minutes(outages: pd.DataFrame) -> float:
    """Sum of all outage durations in minutes."""
    return float(outages["duration_minutes"].sum())


def network_issue_ticket_ratio(tickets: pd.DataFrame, outages: pd.DataFrame) -> float:
    """Ratio of network-category tickets to total outages."""
    network_tickets = tickets[tickets["category"] == "Network"].shape[0]
    n_outages = len(outages)
    if n_outages == 0:
        return 0.0
    return round(network_tickets / n_outages, 2)


def daily_ticket_trend(tickets: pd.DataFrame) -> pd.DataFrame:
    """Daily ticket count trend."""
    tickets = tickets.copy()
    tickets["date"] = tickets["created_date"].dt.date
    trend = tickets.groupby("date").size().reset_index(name="ticket_count")
    trend["date"] = pd.to_datetime(trend["date"])
    return trend.sort_values("date")


def backlog_by_zone(tickets: pd.DataFrame) -> pd.DataFrame:
    """Ticket backlog (Open + In Progress) by zone."""
    backlog = tickets[tickets["status"].isin(["Open", "In Progress"])]
    zone_bl = backlog.groupby("zone").size().reset_index(name="backlog")
    return zone_bl.sort_values("backlog", ascending=False)


def sla_by_channel(tickets: pd.DataFrame, sla_hours: float = 48.0) -> pd.DataFrame:
    """SLA compliance rate grouped by ticket channel."""
    resolved = tickets[tickets["status"].isin(["Resolved", "Closed"])].copy()
    if len(resolved) == 0:
        return pd.DataFrame(columns=["channel", "sla_pct"])
    resolved["within_sla"] = resolved["resolution_hours"] <= sla_hours
    channel_sla = resolved.groupby("channel")["within_sla"].mean().reset_index()
    channel_sla.columns = ["channel", "sla_pct"]
    channel_sla["sla_pct"] = (channel_sla["sla_pct"] * 100).round(1)
    return channel_sla


def outage_vs_tickets(outages: pd.DataFrame, tickets: pd.DataFrame) -> pd.DataFrame:
    """
    Correlate outage minutes with ticket counts per day
    for scatter plot visualisation.
    """
    outages_c = outages.copy()
    tickets_c = tickets.copy()
    outages_c["date"] = outages_c["start_time"].dt.date
    tickets_c["date"] = tickets_c["created_date"].dt.date

    out_daily = outages_c.groupby("date")["duration_minutes"].sum().reset_index()
    out_daily.columns = ["date", "outage_minutes"]

    tkt_daily = tickets_c.groupby("date").size().reset_index(name="ticket_count")

    merged = out_daily.merge(tkt_daily, on="date", how="outer").fillna(0)
    merged["date"] = pd.to_datetime(merged["date"])
    return merged.sort_values("date")


def top_problem_zones(tickets: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Top zones by ticket volume with backlog and avg resolution."""
    zone_stats = tickets.groupby("zone").agg(
        total_tickets=("ticket_id", "count"),
        avg_resolution_hrs=("resolution_hours", "mean"),
    ).reset_index()

    backlog = tickets[tickets["status"].isin(["Open", "In Progress"])]
    zone_backlog = backlog.groupby("zone").size().reset_index(name="backlog")

    zone_stats = zone_stats.merge(zone_backlog, on="zone", how="left")
    zone_stats["backlog"] = zone_stats["backlog"].fillna(0).astype(int)
    zone_stats["avg_resolution_hrs"] = zone_stats["avg_resolution_hrs"].round(1)

    return zone_stats.sort_values("total_tickets", ascending=False).head(top_n)


# ═══════════════════════════════════════════════
# SERVICE TIER KPIs
# ═══════════════════════════════════════════════

def tier_distribution(subscribers: pd.DataFrame) -> pd.DataFrame:
    """Subscriber count by service tier."""
    dist = subscribers["service_tier"].value_counts().reset_index()
    dist.columns = ["service_tier", "count"]
    return dist.sort_values("service_tier")


def ticket_backlog_by_tier(tickets: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Ticket backlog grouped by subscriber service tier."""
    backlog = tickets[tickets["status"].isin(["Open", "In Progress"])].copy()
    merged = backlog.merge(
        subscribers[["subscriber_id", "service_tier"]],
        on="subscriber_id", how="left"
    )
    tier_bl = merged.groupby("service_tier").size().reset_index(name="backlog")
    return tier_bl.sort_values("service_tier")


def sla_compliance_by_tier(
    tickets: pd.DataFrame,
    subscribers: pd.DataFrame,
    sla_hours: float = 48.0,
) -> pd.DataFrame:
    """SLA compliance rate grouped by subscriber service tier."""
    resolved = tickets[tickets["status"].isin(["Resolved", "Closed"])].copy()
    merged = resolved.merge(
        subscribers[["subscriber_id", "service_tier"]],
        on="subscriber_id", how="left"
    )
    merged["within_sla"] = merged["resolution_hours"] <= sla_hours
    tier_sla = merged.groupby("service_tier")["within_sla"].mean().reset_index()
    tier_sla.columns = ["service_tier", "sla_pct"]
    tier_sla["sla_pct"] = (tier_sla["sla_pct"] * 100).round(1)
    return tier_sla.sort_values("service_tier")


# ═══════════════════════════════════════════════
# ANOMALY DETECTION (IQR-based)
# ═══════════════════════════════════════════════

def detect_anomalies_iqr(series: pd.Series, label: str = "value") -> pd.DataFrame:
    """
    Flag anomalies using the IQR method.
    Returns DataFrame with original values and anomaly flag.
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    result = pd.DataFrame({label: series})
    result["anomaly"] = (series < lower) | (series > upper)
    result["lower_bound"] = lower
    result["upper_bound"] = upper
    return result


def resolution_time_anomalies(tickets: pd.DataFrame) -> pd.DataFrame:
    """Detect anomalies in ticket resolution time."""
    resolved = tickets[
        tickets["status"].isin(["Resolved", "Closed"]) &
        tickets["resolution_hours"].notna()
    ].copy()

    if len(resolved) == 0:
        return pd.DataFrame()

    anomalies = detect_anomalies_iqr(resolved["resolution_hours"], "resolution_hours")
    flagged = resolved.loc[anomalies[anomalies["anomaly"]].index].copy()
    flagged["anomaly_type"] = "Resolution Time"
    return flagged[["ticket_id", "zone", "category", "resolution_hours", "anomaly_type"]]


def outage_duration_anomalies(outages: pd.DataFrame) -> pd.DataFrame:
    """Detect anomalies in outage duration."""
    valid = outages[outages["duration_minutes"].notna()].copy()
    if len(valid) == 0:
        return pd.DataFrame()

    anomalies = detect_anomalies_iqr(valid["duration_minutes"], "duration_minutes")
    flagged = valid.loc[anomalies[anomalies["anomaly"]].index].copy()
    flagged["anomaly_type"] = "Outage Duration"
    return flagged[["outage_id", "city", "zone", "duration_minutes", "severity", "anomaly_type"]]


# ═══════════════════════════════════════════════
# EXECUTIVE INSIGHTS GENERATOR
# ═══════════════════════════════════════════════

def generate_executive_summary(
    billing: pd.DataFrame,
    subscribers: pd.DataFrame,
    tickets: pd.DataFrame,
    outages: pd.DataFrame,
) -> str:
    """Auto-generate a dynamic business summary paragraph."""
    rev = total_revenue(billing)
    arpu_val = arpu(billing, subscribers)
    retention = retention_ratio(subscribers)
    overdue = overdue_revenue(billing)
    backlog = ticket_backlog(tickets)
    sla = sla_compliance_rate(tickets)
    outage_min = total_outage_minutes(outages)
    n_active = (subscribers["status"] == "Active").sum()

    # City with highest revenue
    city_rev = revenue_by_city(billing, subscribers)
    top_city = city_rev.iloc[-1]["city"] if len(city_rev) > 0 else "N/A"

    summary = (
        f"ConnectUAE currently serves **{n_active:,}** active subscribers "
        f"generating total revenue of **AED {rev:,.0f}** with an ARPU of **AED {arpu_val:,.2f}**. "
        f"Subscriber retention stands at **{retention:.1f}%**. "
        f"Overdue revenue exposure is **AED {overdue:,.0f}** — "
        f"{'within acceptable limits.' if overdue / max(rev, 1) < 0.1 else 'requires immediate collection action.'} "
        f"**{top_city}** leads in revenue contribution. "
        f"On the operations side, SLA compliance is at **{sla:.1f}%** with **{backlog}** tickets in backlog. "
        f"Total network outage impact this period: **{outage_min:,.0f} minutes**."
    )
    return summary
