"""
analysis/hawkes_model.py
Hawkes Process Implementation — B2B Lead Scoring

Math:
    λ(t) = μ + Σ α_k · exp(-β · (t - t_i))
    where:
        μ    = base intensity (per day, per segment)
        α_k  = excitation jump for event type k
        β    = decay rate
        t_i  = past event timestamps

Conversion probability over next T days:
    P(convert) = 1 - exp(-∫λ(t)dt)   ≈ 1 - exp(-λ(t_now) * T)
"""

import numpy as np
import pandas as pd
from datetime import datetime

# ── Hawkes parameters (learned/calibrated) ─────────────────────────────────

# Base rates μ per industry segment (events per day)
MU = {
    'SaaS':          0.05,
    'FinTech':        0.04,
    'Healthcare':     0.03,
    'Manufacturing':  0.025,
    'Retail':         0.02,
}

# Excitation (α) per event type — demo > proposal > call > email
ALPHA = {
    'email_sent': 0.15,
    'call':       0.30,
    'demo':       0.60,
    'proposal':   0.80,
}

# Decay rate β — higher = memories fade faster
BETA = 0.30

# Prediction window (days)
T_HORIZON = 7


def compute_intensity(lead_events: pd.DataFrame,
                      industry: str,
                      t_now: datetime) -> float:
    """
    Compute Hawkes intensity λ(t_now) for one lead.

    λ(t) = μ + Σ_i α(event_i) · exp(-β · (t_now - t_i))

    Parameters
    ----------
    lead_events : DataFrame with columns [timestamp, event_type]
    industry    : str — used to look up base rate μ
    t_now       : datetime — evaluation point

    Returns
    -------
    float : λ(t_now)
    """
    mu        = MU.get(industry, 0.03)
    intensity = mu

    for _, evt in lead_events.iterrows():
        dt         = (t_now - evt['timestamp']).total_seconds() / 86_400  # days
        if dt < 0:
            continue
        alpha      = ALPHA.get(evt['event_type'], 0.10)
        intensity += alpha * np.exp(-BETA * dt)

    return intensity


def conversion_probability(intensity: float, horizon: float = T_HORIZON) -> float:
    """
    P(at least 1 event in [t_now, t_now+horizon])
    = 1 - exp(-λ(t_now) * horizon)   [Poisson approximation]

    Clipped to [0, 0.99].
    """
    integral = intensity * horizon
    p        = 1 - np.exp(-integral)
    return float(np.clip(p, 0, 0.99))


def score_formula(p_convert: float, deal_size: float) -> float:
    """
    Final_Score = 100 * P(convert_7d) * (deal_size / 100_000)
    Clipped to [0, 100].
    """
    raw = 100 * p_convert * (deal_size / 100_000)
    return round(float(np.clip(raw, 0, 100)), 1)


def action_label(p_convert: float, deal_size: float, days_since_touch: int) -> str:
    """
    Business rules:
      - P(convert) > 0.15 AND deal > $10k  → "Call Now"
      - days_since_touch >= 14 AND P > 0.10 → "Urgent - Decaying"
      - else                                 → "Nurture"
    """
    if days_since_touch >= 14 and p_convert > 0.10:
        return 'Urgent - Decaying'
    if p_convert > 0.15 and deal_size > 10_000:
        return 'Call Now'
    return 'Nurture'


def build_reason(n_demo: int, n_proposal: int, n_call: int,
                 days_since_touch: int) -> str:
    """Build human-readable explanation for the score."""
    parts = []
    if n_demo >= 2:     parts.append(f"{n_demo} demos")
    if n_proposal >= 1: parts.append(f"{n_proposal} proposal(s)")
    if n_call >= 3:     parts.append(f"{n_call} calls")
    if days_since_touch <= 3:  parts.append("touched recently")
    if days_since_touch >= 14: parts.append("⚠ decaying — no contact")
    return ", ".join(parts) if parts else "early stage"


def score_all_leads(leads_df: pd.DataFrame,
                    events_df: pd.DataFrame,
                    t_now: datetime = None) -> pd.DataFrame:
    """
    Main scoring function. Computes Hawkes intensity and final score
    for every lead.

    Parameters
    ----------
    leads_df  : DataFrame from generate_data.generate_leads()
    events_df : DataFrame from generate_data.generate_events()
    t_now     : evaluation timestamp (defaults to max event time)

    Returns
    -------
    scored_df : DataFrame with all features + score columns, sorted by score desc
    """
    if t_now is None:
        t_now = events_df['timestamp'].max()

    rows = []
    for _, lead in leads_df.iterrows():
        lid  = lead['lead_id']
        evts = events_df[events_df['lead_id'] == lid].sort_values('timestamp')

        # Event counts
        n_email    = int((evts['event_type'] == 'email_sent').sum())
        n_call     = int((evts['event_type'] == 'call').sum())
        n_demo     = int((evts['event_type'] == 'demo').sum())
        n_proposal = int((evts['event_type'] == 'proposal').sum())
        n_total    = len(evts)

        last_touch = int((t_now - evts['timestamp'].max()).days) if n_total > 0 else 999

        # Hawkes intensity
        intensity = compute_intensity(evts, lead['industry'], t_now)
        p_conv    = conversion_probability(intensity)
        score     = score_formula(p_conv, lead['deal_size'])
        action    = action_label(p_conv, lead['deal_size'], last_touch)
        reason    = build_reason(n_demo, n_proposal, n_call, last_touch)

        rows.append({
            'lead_id':          lid,
            'industry':         lead['industry'],
            'company_size':     lead['company_size'],
            'deal_size':        lead['deal_size'],
            'converted':        lead['converted'],
            'n_email':          n_email,
            'n_call':           n_call,
            'n_demo':           n_demo,
            'n_proposal':       n_proposal,
            'n_total_events':   n_total,
            'days_since_touch': last_touch,
            'hawkes_intensity': round(intensity, 4),
            'p_convert_7d':     round(p_conv,    3),
            'score':            score,
            'action':           action,
            'reason':           reason,
        })

    scored = pd.DataFrame(rows).sort_values('score', ascending=False).reset_index(drop=True)
    scored.index += 1  # 1-based rank
    return scored


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.generate_data import generate_sample_data

    leads, events = generate_sample_data()
    scored = score_all_leads(leads, events)

    print("Top 10 leads by Hawkes score:")
    print(scored[['lead_id','industry','company_size','score',
                   'p_convert_7d','deal_size','action']].head(10).to_string())
    print(f"\nCall Now  : {(scored['action']=='Call Now').sum()}")
    print(f"Urgent    : {scored['action'].str.contains('Urgent').sum()}")
    print(f"Nurture   : {(scored['action']=='Nurture').sum()}")
