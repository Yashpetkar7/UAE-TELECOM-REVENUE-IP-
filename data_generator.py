"""
data_generator.py
=================
Synthetic data generator for ConnectUAE Telecom Analytics Dashboard.
Generates 5 relational datasets with mandatory data quality issues injected.

Datasets:
    - subscribers.csv   (5,000 rows)
    - usage_records.csv (50,000 rows)
    - billing.csv       (15,000 rows)
    - tickets.csv       (6,000 rows)
    - network_outages.csv (200 rows)

All dates are dynamic — computed relative to today's date.
"""

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

TODAY = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
ANALYTICS_WINDOW = TODAY - timedelta(days=120)
ACTIVATION_START = TODAY - timedelta(days=730)   # 2 years
BILLING_START = TODAY - timedelta(days=90)       # 3 months

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ──── Business distributions ────
CITY_WEIGHTS = {
    "Dubai": 0.35,
    "Abu Dhabi": 0.30,
    "Sharjah": 0.20,
    "Ajman": 0.10,
    "Fujairah": 0.05,
}
CITIES = list(CITY_WEIGHTS.keys())
CITY_PROBS = list(CITY_WEIGHTS.values())

PLAN_TYPES = {"Prepaid": 0.60, "Postpaid": 0.40}
PLAN_NAMES = {
    "Prepaid": ["Basic", "Starter", "Value"],
    "Postpaid": ["Premium", "Unlimited", "Business"],
}
SUBSCRIBER_STATUS = {"Active": 0.85, "Suspended": 0.10, "Churned": 0.05}
PAYMENT_STATUS = {"Paid": 0.70, "Overdue": 0.15, "Partial": 0.10, "Pending": 0.05}

TICKET_CATEGORIES = ["Billing", "Network", "Service", "Technical", "General"]
TICKET_CHANNELS = ["Call Center", "App", "Email", "Walk-in", "Chat"]
TICKET_PRIORITIES = ["Low", "Medium", "High", "Critical"]
TICKET_STATUSES = ["Open", "In Progress", "Resolved", "Closed", "Escalated"]

# Zones per city for operational drill-down
ZONES = {
    "Dubai": ["Dubai Marina", "JLT", "Downtown", "Deira", "Business Bay"],
    "Abu Dhabi": ["Al Reem", "Saadiyat", "Khalifa City", "Mussafah", "Corniche"],
    "Sharjah": ["Al Nahda", "Al Majaz", "Al Khan", "Industrial Area", "Muwaileh"],
    "Ajman": ["Al Nuaimiya", "Al Rashidiya", "Al Jurf"],
    "Fujairah": ["Fujairah City", "Dibba"],
}


# ──────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────

def _random_date(start: datetime, end: datetime) -> datetime:
    """Return a random datetime between start and end."""
    delta = (end - start).total_seconds()
    offset = random.uniform(0, delta)
    return start + timedelta(seconds=offset)


def _weighted_choice(options: dict) -> str:
    """Pick from a dict {value: probability}."""
    return np.random.choice(list(options.keys()), p=list(options.values()))


# ──────────────────────────────────────────────
# 1. SUBSCRIBERS (5,000 rows)
# ──────────────────────────────────────────────

def generate_subscribers(n: int = 5000) -> pd.DataFrame:
    """Generate subscriber master dataset."""
    rows = []
    for i in range(1, n + 1):
        city = np.random.choice(CITIES, p=CITY_PROBS)
        zone = random.choice(ZONES[city])
        plan_type = _weighted_choice(PLAN_TYPES)
        plan_name = random.choice(PLAN_NAMES[plan_type])
        status = _weighted_choice(SUBSCRIBER_STATUS)
        activation = _random_date(ACTIVATION_START, TODAY - timedelta(days=1))

        rows.append({
            "subscriber_id": f"SUB{i:06d}",
            "name": fake.name(),
            "email": fake.email(),
            "phone": f"+9715{random.randint(10000000, 99999999)}",
            "city": city,
            "zone": zone,
            "plan_type": plan_type,
            "plan_name": plan_name,
            "status": status,
            "activation_date": activation.strftime("%Y-%m-%d"),
            "tenure_days": (TODAY - activation).days,
        })

    df = pd.DataFrame(rows)

    # ── Inject quality issues ──

    # Duplicate subscriber_id (~80 rows)
    dup_idx = np.random.choice(df.index, size=80, replace=False)
    dups = df.loc[dup_idx].copy()
    df = pd.concat([df, dups], ignore_index=True)

    # Inconsistent plan_type labels
    tamper = np.random.choice(df.index, size=50, replace=False)
    variations = {"Prepaid": ["prepaid", "Pre-Paid", "PREPAID", "Pre paid"],
                  "Postpaid": ["postpaid", "Post-Paid", "POSTPAID", "Post paid"]}
    for idx in tamper:
        original = df.at[idx, "plan_type"]
        df.at[idx, "plan_type"] = random.choice(variations.get(original, [original]))

    # Inconsistent city labels
    tamper_city = np.random.choice(df.index, size=40, replace=False)
    city_vars = {
        "Dubai": ["dubai", "DUBAI", "Dubaii"],
        "Abu Dhabi": ["abu dhabi", "ABU DHABI", "Abu-Dhabi", "Abudhabi"],
        "Sharjah": ["sharjah", "SHARJAH", "Sharja"],
        "Ajman": ["ajman", "AJMAN"],
        "Fujairah": ["fujairah", "FUJAIRAH", "Fujairah "],
    }
    for idx in tamper_city:
        original = df.at[idx, "city"]
        df.at[idx, "city"] = random.choice(city_vars.get(original, [original]))

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


# ──────────────────────────────────────────────
# 2. USAGE RECORDS (50,000 rows)
# ──────────────────────────────────────────────

def generate_usage(subscribers: pd.DataFrame, n: int = 50000) -> pd.DataFrame:
    """Generate daily usage records linked to subscribers."""
    sub_ids = subscribers["subscriber_id"].unique()
    rows = []
    for _ in range(n):
        sid = random.choice(sub_ids)
        usage_date = _random_date(ANALYTICS_WINDOW, TODAY)
        rows.append({
            "usage_id": f"USG{_ + 1:07d}",
            "subscriber_id": sid,
            "usage_date": usage_date.strftime("%Y-%m-%d"),
            "data_usage_gb": round(np.random.lognormal(mean=1.5, sigma=0.8), 2),
            "voice_minutes": round(np.random.exponential(scale=60), 1),
            "sms_count": np.random.poisson(lam=5),
        })

    df = pd.DataFrame(rows)

    # ── Inject quality issues ──

    # Missing data_usage_gb (~5%)
    missing_idx = np.random.choice(df.index, size=int(len(df) * 0.05), replace=False)
    df.loc[missing_idx, "data_usage_gb"] = np.nan

    # Outliers: data usage > 500 GB (~30 rows)
    outlier_idx = np.random.choice(df.index, size=30, replace=False)
    df.loc[outlier_idx, "data_usage_gb"] = np.random.uniform(500, 1200, size=30).round(2)

    # Impossible: usage before activation date (~40 rows)
    activation_map = subscribers.drop_duplicates("subscriber_id").set_index("subscriber_id")["activation_date"]
    impossible_idx = np.random.choice(df.index, size=40, replace=False)
    for idx in impossible_idx:
        sid = df.at[idx, "subscriber_id"]
        if sid in activation_map.index:
            act_date = pd.to_datetime(activation_map[sid])
            bad_date = act_date - timedelta(days=random.randint(30, 365))
            df.at[idx, "usage_date"] = bad_date.strftime("%Y-%m-%d")

    return df


# ──────────────────────────────────────────────
# 3. BILLING (15,000 rows)
# ──────────────────────────────────────────────

def generate_billing(subscribers: pd.DataFrame, n: int = 15000) -> pd.DataFrame:
    """Generate billing records linked to subscribers."""
    sub_ids = subscribers["subscriber_id"].unique()
    rows = []
    for i in range(1, n + 1):
        sid = random.choice(sub_ids)
        bill_date = _random_date(BILLING_START, TODAY)
        status = _weighted_choice(PAYMENT_STATUS)
        amount = round(np.random.lognormal(mean=5.0, sigma=0.7), 2)  # AED
        payment_date = None
        if status == "Paid":
            payment_date = (bill_date + timedelta(days=random.randint(1, 30))).strftime("%Y-%m-%d")
        elif status == "Partial":
            payment_date = (bill_date + timedelta(days=random.randint(5, 45))).strftime("%Y-%m-%d")

        rows.append({
            "bill_id": f"BILL{i:06d}",
            "subscriber_id": sid,
            "bill_date": bill_date.strftime("%Y-%m-%d"),
            "amount_aed": amount,
            "payment_status": status,
            "payment_date": payment_date,
            "credit_adjustment_aed": round(random.uniform(0, 20), 2) if random.random() < 0.08 else 0.0,
        })

    df = pd.DataFrame(rows)

    # ── Inject quality issues ──

    # Duplicate bill_id (~40 rows)
    dup_idx = np.random.choice(df.index, size=40, replace=False)
    dups = df.loc[dup_idx].copy()
    df = pd.concat([df, dups], ignore_index=True)

    # Missing payment_date for some Paid bills (~200 rows)
    paid_idx = df[df["payment_status"] == "Paid"].index
    if len(paid_idx) >= 200:
        null_pay = np.random.choice(paid_idx, size=200, replace=False)
        df.loc[null_pay, "payment_date"] = None

    # Outliers: bills > AED 5000 (~25 rows)
    outlier_idx = np.random.choice(df.index, size=25, replace=False)
    df.loc[outlier_idx, "amount_aed"] = np.random.uniform(5000, 20000, size=25).round(2)

    # Negative bill amount (~15 rows)
    neg_idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[neg_idx, "amount_aed"] = -1 * np.random.uniform(10, 500, size=15).round(2)

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


# ──────────────────────────────────────────────
# 4. TICKETS (6,000 rows)
# ──────────────────────────────────────────────

def generate_tickets(subscribers: pd.DataFrame, n: int = 6000) -> pd.DataFrame:
    """Generate service tickets linked to subscribers."""
    sub_ids = subscribers["subscriber_id"].unique()
    teams = ["Team Alpha", "Team Beta", "Team Gamma", "Team Delta"]

    # Build fast city lookup from subscribers (deduplicated)
    sub_city_map = subscribers.drop_duplicates("subscriber_id").set_index("subscriber_id")["city"].to_dict()
    city_normalize = {"Abudhabi": "Abu Dhabi", "Abu-Dhabi": "Abu Dhabi",
                      "Dubaii": "Dubai", "Sharja": "Sharjah"}

    rows = []
    for i in range(1, n + 1):
        sid = random.choice(sub_ids)
        city = sub_city_map.get(sid, "Dubai")
        # Normalize city for zone lookup
        city_clean = city.strip().title()
        city_clean = city_normalize.get(city_clean, city_clean)
        zone = random.choice(ZONES.get(city_clean, ["Unknown"]))

        created = _random_date(ANALYTICS_WINDOW, TODAY)
        status = random.choice(TICKET_STATUSES)
        resolution_date = None
        resolution_hours = None
        if status in ("Resolved", "Closed"):
            res_delta = timedelta(hours=random.uniform(0.5, 168))  # up to 7 days
            resolution_date = (created + res_delta).strftime("%Y-%m-%d %H:%M:%S")
            resolution_hours = round(res_delta.total_seconds() / 3600, 2)

        rows.append({
            "ticket_id": f"TKT{i:06d}",
            "subscriber_id": sid,
            "city": city,
            "zone": zone,
            "category": random.choice(TICKET_CATEGORIES),
            "channel": random.choice(TICKET_CHANNELS),
            "priority": random.choice(TICKET_PRIORITIES),
            "status": status,
            "created_date": created.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution_date": resolution_date,
            "resolution_hours": resolution_hours,
            "assigned_team": random.choice(teams),
        })

    df = pd.DataFrame(rows)

    # ── Inject quality issues ──

    # Duplicate ticket_id (~60 rows)
    dup_idx = np.random.choice(df.index, size=60, replace=False)
    dups = df.loc[dup_idx].copy()
    df = pd.concat([df, dups], ignore_index=True)

    # Missing resolution_date for some Resolved tickets (~100 rows)
    resolved_idx = df[df["status"].isin(["Resolved", "Closed"])].index
    if len(resolved_idx) >= 100:
        null_res = np.random.choice(resolved_idx, size=100, replace=False)
        df.loc[null_res, "resolution_date"] = None

    # Impossible: resolution before creation (~30 rows)
    impossible_idx = np.random.choice(df.index, size=30, replace=False)
    for idx in impossible_idx:
        created = pd.to_datetime(df.at[idx, "created_date"])
        bad_res = created - timedelta(hours=random.randint(1, 72))
        df.at[idx, "resolution_date"] = bad_res.strftime("%Y-%m-%d %H:%M:%S")
        df.at[idx, "status"] = "Resolved"

    # Inconsistent ticket status labels
    tamper_status = np.random.choice(df.index, size=50, replace=False)
    status_vars = {
        "Open": ["open", "OPEN", "Opn"],
        "Resolved": ["resolved", "RESOLVED", "Reslvd"],
        "Closed": ["closed", "CLOSED", "Clsd"],
        "In Progress": ["in progress", "IN PROGRESS", "In-Progress"],
        "Escalated": ["escalated", "ESCALATED"],
    }
    for idx in tamper_status:
        original = df.at[idx, "status"]
        df.at[idx, "status"] = random.choice(status_vars.get(original, [original]))

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


# ──────────────────────────────────────────────
# 5. NETWORK OUTAGES (200 rows)
# ──────────────────────────────────────────────

def generate_outages(n: int = 200) -> pd.DataFrame:
    """Generate network outage records."""
    rows = []
    for i in range(1, n + 1):
        city = np.random.choice(CITIES, p=CITY_PROBS)
        zone = random.choice(ZONES[city])
        start = _random_date(ANALYTICS_WINDOW, TODAY - timedelta(hours=1))
        duration_min = round(np.random.lognormal(mean=3.5, sigma=1.0), 1)
        end = start + timedelta(minutes=duration_min)
        severity = random.choice(["Minor", "Major", "Critical"])
        cause = random.choice([
            "Fiber Cut", "Power Failure", "Equipment Malfunction",
            "Software Bug", "Weather", "Planned Maintenance",
        ])

        rows.append({
            "outage_id": f"OUT{i:04d}",
            "city": city,
            "zone": zone,
            "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": end.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_minutes": duration_min,
            "severity": severity,
            "cause": cause,
        })

    df = pd.DataFrame(rows)

    # ── Inject quality issues ──

    # Missing outage duration (~10 rows)
    null_dur = np.random.choice(df.index, size=10, replace=False)
    df.loc[null_dur, "duration_minutes"] = np.nan

    # Outliers: outage > 1440 minutes (~8 rows)
    outlier_idx = np.random.choice(df.index, size=8, replace=False)
    df.loc[outlier_idx, "duration_minutes"] = np.random.uniform(1440, 5000, size=8).round(1)

    return df


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

def generate_all_data():
    """Generate all datasets and save to data/ directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("🔄 Generating subscribers...")
    subscribers = generate_subscribers()
    subscribers.to_csv(os.path.join(OUTPUT_DIR, "subscribers.csv"), index=False)
    print(f"   ✅ subscribers.csv → {len(subscribers)} rows")

    print("🔄 Generating usage records...")
    usage = generate_usage(subscribers)
    usage.to_csv(os.path.join(OUTPUT_DIR, "usage_records.csv"), index=False)
    print(f"   ✅ usage_records.csv → {len(usage)} rows")

    print("🔄 Generating billing...")
    billing = generate_billing(subscribers)
    billing.to_csv(os.path.join(OUTPUT_DIR, "billing.csv"), index=False)
    print(f"   ✅ billing.csv → {len(billing)} rows")

    print("🔄 Generating tickets...")
    tickets = generate_tickets(subscribers)
    tickets.to_csv(os.path.join(OUTPUT_DIR, "tickets.csv"), index=False)
    print(f"   ✅ tickets.csv → {len(tickets)} rows")

    print("🔄 Generating network outages...")
    outages = generate_outages()
    outages.to_csv(os.path.join(OUTPUT_DIR, "network_outages.csv"), index=False)
    print(f"   ✅ network_outages.csv → {len(outages)} rows")

    print("\n✅ All datasets generated successfully.")
    return subscribers, usage, billing, tickets, outages


if __name__ == "__main__":
    generate_all_data()
