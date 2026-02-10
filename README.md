# ConnectUAE Telecom Analytics Dashboard

## Business Problem

ConnectUAE serves 500,000+ subscribers across the UAE. Leadership requires a unified analytics platform to:

- Track revenue performance and ARPU trends across cities and plan types
- Monitor subscriber retention and identify churn risk
- Detect overdue payment exposure for proactive collections
- Measure service ticket SLA compliance and operational efficiency
- Correlate network outages with complaint spikes
- Enable data-driven executive and operational decision-making

This dashboard consolidates revenue analytics and service operations into a single interactive Streamlit application with dynamic filtering, KPI cards, and drill-down capabilities.

---

## Project Structure

```text
project/
├── app.py                  # Streamlit dashboard application
├── data_generator.py       # Synthetic data generation (5 relational datasets)
├── data_cleaning.py        # Full data cleaning pipeline
├── kpi_engine.py           # Reusable KPI computation engine
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── data/
    ├── subscribers.csv          # Raw subscriber data
    ├── usage_records.csv        # Raw usage records
    ├── billing.csv              # Raw billing data
    ├── tickets.csv              # Raw service tickets
    ├── network_outages.csv      # Raw outage logs
    ├── subscribers_clean.csv    # Cleaned (generated after pipeline)
    ├── usage_records_clean.csv
    ├── billing_clean.csv
    ├── tickets_clean.csv
    └── network_outages_clean.csv
```

---

## Data Generation Logic

All data is synthetically generated using Faker and NumPy with controlled distributions:

| Dataset         | Rows   | Key Relationships                                    |
|-----------------|--------|------------------------------------------------------|
| Subscribers     | 5,000  | Master table — all others link via subscriber_id     |
| Usage Records   | 50,000 | Daily usage per subscriber                           |
| Billing         | 15,000 | Bills per subscriber (last 3 months)                 |
| Tickets         | 6,000  | Service tickets per subscriber                       |
| Network Outages | 200    | Infrastructure events by city/zone                   |

**Business Distributions:**

- Cities: Dubai 35%, Abu Dhabi 30%, Sharjah 20%, Ajman 10%, Fujairah 5%
- Plan Types: Prepaid 60%, Postpaid 40%
- Subscriber Status: Active 85%, Suspended 10%, Churned 5%
- Payment Status: Paid 70%, Overdue 15%, Partial 10%, Pending 5%

**Injected Data Quality Issues:**

- Missing values (usage, payment dates, resolution dates, outage duration)
- Duplicate primary keys (subscriber_id, ticket_id, bill_id)
- Inconsistent text labels (city names, plan types, ticket statuses)
- Outliers (usage > 500GB, bills > AED 5000, outages > 1440 min)
- Impossible values (resolution before ticket creation, usage before activation, negative bills)

---

## Data Cleaning Methodology

The cleaning pipeline (`data_cleaning.py`) performs:

1. **Duplicate Removal** — Deduplicate on primary keys (subscriber_id, bill_id, ticket_id)
2. **Label Standardization** — Map city/plan/status variations to canonical values
3. **Missing Value Imputation** — Median imputation for usage; date-based fixes for payment/resolution dates
4. **Outlier Capping** — Cap to realistic telecom ranges (usage ≤ 200GB, bills ≤ AED 3000, outages ≤ 1440 min)
5. **Impossible Date Fixes** — Ensure resolution > creation, usage > activation
6. **Duration Recalculation** — Recompute outage duration from start/end timestamps
7. **Service Tier Assignment** — Rule-based Priority 1–4 classification

---

## KPI Definitions

### Executive KPIs

| KPI                     | Formula                                              |
|-------------------------|------------------------------------------------------|
| Total Revenue           | SUM(amount_aed) from billing                         |
| ARPU                    | Total Revenue / Count of Active Subscribers          |
| Revenue Mix             | Revenue grouped by plan type with percentage share   |
| Retention Ratio         | Active / (Active + Churned) × 100                    |
| Overdue Revenue         | SUM(amount_aed) WHERE payment_status = 'Overdue'     |
| Revenue by City         | Revenue grouped by subscriber city                   |
| Credit Adjustment Total | SUM(credit_adjustment_aed) from billing              |

### Operational KPIs

| KPI                        | Formula                                              |
|----------------------------|------------------------------------------------------|
| Ticket Volume              | COUNT of tickets in filtered period                  |
| SLA Compliance Rate        | % of resolved tickets with resolution_hours ≤ 48     |
| Avg Resolution Time        | MEAN(resolution_hours) for resolved tickets          |
| Ticket Backlog             | COUNT WHERE status IN ('Open', 'In Progress')        |
| Escalation Rate            | COUNT(Escalated) / Total Tickets × 100               |
| Total Outage Minutes       | SUM(duration_minutes) from outages                   |
| Network Issue Ticket Ratio | COUNT(Network tickets) / COUNT(outages)              |

### Service Tier Classification

| Tier       | Rule                                          |
|------------|-----------------------------------------------|
| Priority 1 | Postpaid + Unlimited OR tenure > 3 years      |
| Priority 2 | Postpaid + Premium OR tenure > 1 year         |
| Priority 3 | Other Postpaid                                |
| Priority 4 | All Prepaid                                   |

---

## How to Run Locally

### Prerequisites

- Python 3.10+
- pip

### Steps

```bash
# 1. Navigate to project directory
cd project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data
python data_generator.py

# 4. Run data cleaning pipeline
python data_cleaning.py

# 5. Launch dashboard
streamlit run app.py
```

> **Note:** Steps 3 and 4 are optional — the dashboard (`app.py`) will auto-generate and clean data on first launch if the `data/` folder is empty.

---

## Dashboard Features

### Executive View

- KPI Cards: Total Revenue, ARPU, Retention Rate, Overdue Revenue
- Charts: Monthly ARPU Trend, Revenue by Plan Type, Revenue by City, Payment Status Pie
- Auto-generated executive summary text
- Service tier distribution, backlog by tier, SLA by tier

### Manager View

- KPI Cards: SLA Compliance, Ticket Backlog, Avg Resolution Time, Outage Minutes
- Charts: Daily Ticket Trend, Backlog by Zone, SLA by Channel, Outage vs Tickets Scatter
- Top Problem Zones sortable table
- Zone drill-down: category distribution, team resolution performance, recent outages
- Service tier analysis
- IQR-based anomaly detection for resolution times and outage durations

### Sidebar Filters

All filters affect every chart and KPI:

- Date Range
- City (multi-select)
- Plan Type
- Plan Name
- Ticket Category
- Subscriber Status
- Executive / Manager view toggle

---

## Future Enhancement Ideas

1. **Predictive Churn Model** — ML model to flag at-risk subscribers before they churn
2. **Real-time Data Ingestion** — Connect to streaming APIs for live KPI updates
3. **Geo-visualization** — Map-based view of outages and ticket density across UAE
4. **Automated Alerts** — Email/SMS alerts when KPIs breach thresholds
5. **Export & Scheduling** — PDF report generation with scheduled email delivery
6. **RBAC** — Role-based access control for different dashboard views
7. **A/B Testing Framework** — Test plan pricing or service changes with subscriber segments
8. **NLP Ticket Analysis** — Natural language processing on ticket descriptions for root cause clustering
