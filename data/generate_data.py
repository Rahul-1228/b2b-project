"""
data/generate_data.py
Generates synthetic B2B CRM data:
  - leads  : lead_id | created_date | industry | company_size | converted | deal_size
  - events : lead_id | timestamp    | event_type
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

INDUSTRIES   = ['SaaS', 'FinTech', 'Healthcare', 'Manufacturing', 'Retail']
SIZES        = ['SMB', 'Mid-Market', 'Enterprise']
EVENT_TYPES  = ['email_sent', 'call', 'demo', 'proposal']
EVENT_PROBS  = [0.45, 0.30, 0.15, 0.10]
N_LEADS      = 200
START_DATE   = datetime(2024, 1, 1)
END_DATE     = datetime(2024, 8, 1)


def generate_leads(n: int = N_LEADS, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic leads table."""
    np.random.seed(seed)
    rows = []
    for i in range(1, n + 1):
        industry = np.random.choice(INDUSTRIES)
        size     = np.random.choice(SIZES)
        created  = START_DATE + timedelta(days=np.random.randint(0, 180))

        # Conversion probability by segment
        p = 0.10
        if size == 'Enterprise':  p += 0.25
        if size == 'Mid-Market':  p += 0.12
        if industry == 'SaaS':    p += 0.10
        if industry == 'FinTech': p += 0.08
        p = min(p, 0.85)

        # Deal size by segment
        if size == 'Enterprise':
            deal = np.random.randint(50_000, 200_000)
        elif size == 'Mid-Market':
            deal = np.random.randint(15_000,  60_000)
        else:
            deal = np.random.randint(5_000,   20_000)

        rows.append({
            'lead_id':      i,
            'industry':     industry,
            'company_size': size,
            'created_date': created,
            'converted':    int(np.random.random() < p),
            'deal_size':    deal,
        })

    df = pd.DataFrame(rows)
    df['created_date'] = pd.to_datetime(df['created_date'])
    return df


def generate_events(leads_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic event sequences for each lead."""
    np.random.seed(seed)
    rows = []
    for _, lead in leads_df.iterrows():
        t         = lead['created_date']
        n_events  = np.random.randint(2, 12)
        for _ in range(n_events):
            gap = timedelta(days=np.random.exponential(7))
            t   = t + gap
            if t > END_DATE:
                break
            event_type = np.random.choice(EVENT_TYPES, p=EVENT_PROBS)
            rows.append({
                'lead_id':    lead['lead_id'],
                'timestamp':  t,
                'event_type': event_type,
            })

    df = pd.DataFrame(rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values(['lead_id', 'timestamp']).reset_index(drop=True)


def generate_sample_data(seed: int = 42):
    """
    Returns (leads_df, events_df).
    Main entry point used by main.py.
    """
    leads  = generate_leads(N_LEADS, seed)
    events = generate_events(leads, seed)
    return leads, events


if __name__ == '__main__':
    leads, events = generate_sample_data()
    print(f"Leads  : {len(leads):,} rows")
    print(f"Events : {len(events):,} rows")
    print("\nLeads sample:")
    print(leads.head(5).to_string(index=False))
    print("\nEvents sample:")
    print(events.head(10).to_string(index=False))
