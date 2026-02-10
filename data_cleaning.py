"""
data_cleaning.py
================
Full data cleaning pipeline for ConnectUAE Telecom datasets.

Pipeline steps:
    1. Remove duplicates on primary keys
    2. Standardize text labels (city, plan_type, status)
    3. Impute missing values
    4. Fix inconsistent payment date / resolution date
    5. Cap outliers to realistic telecom ranges
    6. Fix impossible date sequences
    7. Recalculate outage duration from timestamps
    8. Service tier classification (rule-based)
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TODAY = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)


# ──────────────────────────────────────────────
# Label standardisation maps
# ──────────────────────────────────────────────

CITY_STANDARD = {
    "dubai": "Dubai", "DUBAI": "Dubai", "Dubaii": "Dubai", "dubaii": "Dubai",
    "abu dhabi": "Abu Dhabi", "ABU DHABI": "Abu Dhabi", "Abu-Dhabi": "Abu Dhabi",
    "abu-dhabi": "Abu Dhabi", "Abudhabi": "Abu Dhabi", "abudhabi": "Abu Dhabi",
    "sharjah": "Sharjah", "SHARJAH": "Sharjah", "Sharja": "Sharjah", "sharja": "Sharjah",
    "ajman": "Ajman", "AJMAN": "Ajman",
    "fujairah": "Fujairah", "FUJAIRAH": "Fujairah", "Fujairah ": "Fujairah",
    "fujairah ": "Fujairah",
}

PLAN_TYPE_STANDARD = {
    "prepaid": "Prepaid", "Pre-Paid": "Prepaid", "PREPAID": "Prepaid",
    "Pre paid": "Prepaid", "pre paid": "Prepaid", "pre-paid": "Prepaid",
    "postpaid": "Postpaid", "Post-Paid": "Postpaid", "POSTPAID": "Postpaid",
    "Post paid": "Postpaid", "post paid": "Postpaid", "post-paid": "Postpaid",
}

TICKET_STATUS_STANDARD = {
    "open": "Open", "OPEN": "Open", "Opn": "Open", "opn": "Open",
    "resolved": "Resolved", "RESOLVED": "Resolved", "Reslvd": "Resolved", "reslvd": "Resolved",
    "closed": "Closed", "CLOSED": "Closed", "Clsd": "Closed", "clsd": "Closed",
    "in progress": "In Progress", "IN PROGRESS": "In Progress",
    "In-Progress": "In Progress", "in-progress": "In Progress",
    "escalated": "Escalated", "ESCALATED": "Escalated",
}

# Realistic caps
MAX_DATA_USAGE_GB = 200.0      # Monthly cap
MAX_BILL_AED = 3000.0          # Realistic max bill
MAX_OUTAGE_MINUTES = 1440.0    # 24 hours
MAX_RESOLUTION_HOURS = 168.0   # 7 days


# ──────────────────────────────────────────────
# 1. Clean Subscribers
# ──────────────────────────────────────────────

def clean_subscribers(df: pd.DataFrame) -> pd.DataFrame:
    """Clean subscriber master data."""
    initial = len(df)

    # Remove duplicates on subscriber_id — keep first
    df = df.drop_duplicates(subset=["subscriber_id"], keep="first").copy()

    # Standardize city
    df["city"] = df["city"].str.strip().replace(CITY_STANDARD)
    # Safety: title-case anything still non-standard
    valid_cities = {"Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Fujairah"}
    df.loc[~df["city"].isin(valid_cities), "city"] = df.loc[
        ~df["city"].isin(valid_cities), "city"
    ].str.strip().str.title()

    # Standardize plan_type
    df["plan_type"] = df["plan_type"].str.strip().replace(PLAN_TYPE_STANDARD)
    valid_plans = {"Prepaid", "Postpaid"}
    df.loc[~df["plan_type"].isin(valid_plans), "plan_type"] = df.loc[
        ~df["plan_type"].isin(valid_plans), "plan_type"
    ].str.strip().str.title()
    # Final fallback
    df.loc[~df["plan_type"].isin(valid_plans), "plan_type"] = "Prepaid"

    # Parse activation_date
    df["activation_date"] = pd.to_datetime(df["activation_date"], errors="coerce")

    # Recalculate tenure_days
    df["tenure_days"] = (TODAY - df["activation_date"]).dt.days

    # Standardize status
    df["status"] = df["status"].str.strip().str.title()
    valid_status = {"Active", "Suspended", "Churned"}
    df.loc[~df["status"].isin(valid_status), "status"] = "Active"

    # ── Service Tier Classification ──
    df["service_tier"] = _classify_service_tier(df)

    print(f"   Subscribers: {initial} → {len(df)} (removed {initial - len(df)} duplicates)")
    return df.reset_index(drop=True)


def _classify_service_tier(df: pd.DataFrame) -> pd.Series:
    """
    Rule-based service tier classification.
        Priority 1: Postpaid + Unlimited OR tenure > 3 years
        Priority 2: Postpaid + Premium  OR tenure > 1 year
        Priority 3: Other Postpaid
        Priority 4: All Prepaid
    """
    tier = pd.Series("Priority 4", index=df.index)  # default: Prepaid

    is_postpaid = df["plan_type"] == "Postpaid"
    is_unlimited = df["plan_name"].str.strip().str.lower() == "unlimited"
    is_premium = df["plan_name"].str.strip().str.lower() == "premium"
    tenure_3yr = df["tenure_days"] > (365 * 3)
    tenure_1yr = df["tenure_days"] > 365

    # Priority 3: Other Postpaid
    tier[is_postpaid] = "Priority 3"

    # Priority 2: Postpaid + Premium OR tenure > 1 year
    tier[(is_postpaid & is_premium) | tenure_1yr] = "Priority 2"

    # Priority 1: Postpaid + Unlimited OR tenure > 3 years
    tier[(is_postpaid & is_unlimited) | tenure_3yr] = "Priority 1"

    return tier


# ──────────────────────────────────────────────
# 2. Clean Usage Records
# ──────────────────────────────────────────────

def clean_usage(df: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    """Clean usage records dataset."""
    initial = len(df)

    # Parse dates
    df["usage_date"] = pd.to_datetime(df["usage_date"], errors="coerce")

    # Impute missing data_usage_gb with median
    median_usage = df["data_usage_gb"].median()
    df["data_usage_gb"] = df["data_usage_gb"].fillna(median_usage)

    # Cap outlier data usage
    df.loc[df["data_usage_gb"] > MAX_DATA_USAGE_GB, "data_usage_gb"] = MAX_DATA_USAGE_GB

    # Fix impossible: usage before activation
    activation_map = subscribers.set_index("subscriber_id")["activation_date"]
    df = df.merge(
        activation_map.rename("activation_date"), left_on="subscriber_id",
        right_index=True, how="left"
    )
    # Where usage_date < activation_date, set usage_date = activation_date
    bad_mask = df["usage_date"] < df["activation_date"]
    df.loc[bad_mask, "usage_date"] = df.loc[bad_mask, "activation_date"]
    df = df.drop(columns=["activation_date"])

    # Ensure non-negative values
    df["voice_minutes"] = df["voice_minutes"].clip(lower=0)
    df["sms_count"] = df["sms_count"].clip(lower=0)

    print(f"   Usage records: {initial} → {len(df)} (cleaned)")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────
# 3. Clean Billing
# ──────────────────────────────────────────────

def clean_billing(df: pd.DataFrame) -> pd.DataFrame:
    """Clean billing dataset."""
    initial = len(df)

    # Remove duplicates on bill_id
    df = df.drop_duplicates(subset=["bill_id"], keep="first").copy()

    # Parse dates
    df["bill_date"] = pd.to_datetime(df["bill_date"], errors="coerce")
    df["payment_date"] = pd.to_datetime(df["payment_date"], errors="coerce")

    # Fix negative amounts — take absolute value
    df["amount_aed"] = df["amount_aed"].abs()

    # Cap outlier bills
    df.loc[df["amount_aed"] > MAX_BILL_AED, "amount_aed"] = MAX_BILL_AED

    # Standardize payment_status
    df["payment_status"] = df["payment_status"].str.strip().str.title()
    valid_pay = {"Paid", "Overdue", "Partial", "Pending"}
    df.loc[~df["payment_status"].isin(valid_pay), "payment_status"] = "Pending"

    # Fix: Paid bills with missing payment_date → bill_date + 7 days
    paid_no_date = (df["payment_status"] == "Paid") & df["payment_date"].isna()
    df.loc[paid_no_date, "payment_date"] = df.loc[paid_no_date, "bill_date"] + timedelta(days=7)

    # Ensure credit_adjustment_aed is non-negative
    df["credit_adjustment_aed"] = df["credit_adjustment_aed"].clip(lower=0)

    print(f"   Billing: {initial} → {len(df)} (removed {initial - len(df)} duplicates)")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────
# 4. Clean Tickets
# ──────────────────────────────────────────────

def clean_tickets(df: pd.DataFrame) -> pd.DataFrame:
    """Clean service tickets dataset."""
    initial = len(df)

    # Remove duplicates on ticket_id
    df = df.drop_duplicates(subset=["ticket_id"], keep="first").copy()

    # Parse dates
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["resolution_date"] = pd.to_datetime(df["resolution_date"], errors="coerce")

    # Standardize status
    df["status"] = df["status"].str.strip().replace(TICKET_STATUS_STANDARD)
    valid_st = {"Open", "In Progress", "Resolved", "Closed", "Escalated"}
    df.loc[~df["status"].isin(valid_st), "status"] = df.loc[
        ~df["status"].isin(valid_st), "status"
    ].str.strip().str.title()
    df.loc[~df["status"].isin(valid_st), "status"] = "Open"

    # Standardize city
    df["city"] = df["city"].str.strip().replace(CITY_STANDARD)
    valid_cities = {"Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Fujairah"}
    df.loc[~df["city"].isin(valid_cities), "city"] = df.loc[
        ~df["city"].isin(valid_cities), "city"
    ].str.strip().str.title()

    # Fix impossible: resolution_date before created_date
    bad_res = df["resolution_date"] < df["created_date"]
    df.loc[bad_res, "resolution_date"] = df.loc[bad_res, "created_date"] + timedelta(hours=24)

    # Fix: Resolved / Closed tickets with missing resolution_date
    resolved_no_date = df["status"].isin(["Resolved", "Closed"]) & df["resolution_date"].isna()
    df.loc[resolved_no_date, "resolution_date"] = (
        df.loc[resolved_no_date, "created_date"] + timedelta(hours=48)
    )

    # Recalculate resolution_hours
    has_resolution = df["resolution_date"].notna() & df["created_date"].notna()
    df.loc[has_resolution, "resolution_hours"] = (
        (df.loc[has_resolution, "resolution_date"] - df.loc[has_resolution, "created_date"])
        .dt.total_seconds() / 3600
    ).round(2)

    # Cap resolution hours
    df.loc[df["resolution_hours"] > MAX_RESOLUTION_HOURS, "resolution_hours"] = MAX_RESOLUTION_HOURS

    print(f"   Tickets: {initial} → {len(df)} (removed {initial - len(df)} duplicates)")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────
# 5. Clean Network Outages
# ──────────────────────────────────────────────

def clean_outages(df: pd.DataFrame) -> pd.DataFrame:
    """Clean network outage dataset."""
    initial = len(df)

    # Parse timestamps
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")

    # Recalculate duration from timestamps
    df["duration_minutes"] = (
        (df["end_time"] - df["start_time"]).dt.total_seconds() / 60
    ).round(1)

    # Fix negative or zero duration
    bad_dur = df["duration_minutes"] <= 0
    df.loc[bad_dur, "duration_minutes"] = np.nan

    # Impute missing duration with median
    median_dur = df["duration_minutes"].median()
    df["duration_minutes"] = df["duration_minutes"].fillna(median_dur)

    # Cap outage duration
    df.loc[df["duration_minutes"] > MAX_OUTAGE_MINUTES, "duration_minutes"] = MAX_OUTAGE_MINUTES

    # Standardize city
    df["city"] = df["city"].str.strip().replace(CITY_STANDARD)

    print(f"   Outages: {initial} rows cleaned")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────
# Master pipeline
# ──────────────────────────────────────────────

def run_cleaning_pipeline() -> dict:
    """
    Execute the full cleaning pipeline on all datasets.
    Returns dict of cleaned DataFrames.
    """
    print("🧹 Starting data cleaning pipeline...\n")

    # Load raw data
    subscribers = pd.read_csv(os.path.join(DATA_DIR, "subscribers.csv"))
    usage = pd.read_csv(os.path.join(DATA_DIR, "usage_records.csv"))
    billing = pd.read_csv(os.path.join(DATA_DIR, "billing.csv"))
    tickets = pd.read_csv(os.path.join(DATA_DIR, "tickets.csv"))
    outages = pd.read_csv(os.path.join(DATA_DIR, "network_outages.csv"))

    # Clean each dataset
    subscribers_clean = clean_subscribers(subscribers)
    usage_clean = clean_usage(usage, subscribers_clean)
    billing_clean = clean_billing(billing)
    tickets_clean = clean_tickets(tickets)
    outages_clean = clean_outages(outages)

    # Save cleaned data
    subscribers_clean.to_csv(os.path.join(DATA_DIR, "subscribers_clean.csv"), index=False)
    usage_clean.to_csv(os.path.join(DATA_DIR, "usage_records_clean.csv"), index=False)
    billing_clean.to_csv(os.path.join(DATA_DIR, "billing_clean.csv"), index=False)
    tickets_clean.to_csv(os.path.join(DATA_DIR, "tickets_clean.csv"), index=False)
    outages_clean.to_csv(os.path.join(DATA_DIR, "network_outages_clean.csv"), index=False)

    print("\n✅ All datasets cleaned and saved.")

    return {
        "subscribers": subscribers_clean,
        "usage": usage_clean,
        "billing": billing_clean,
        "tickets": tickets_clean,
        "outages": outages_clean,
    }


if __name__ == "__main__":
    run_cleaning_pipeline()
