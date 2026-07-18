"""
api/score_api.py
FastAPI Lead Scoring API

Run:  uvicorn api.score_api:app --reload --port 8000

Endpoints:
  POST /score        → score a single lead
  GET  /leads        → get all scored leads (ranked)
  GET  /health       → health check
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
from datetime import datetime

from data.generate_data    import generate_sample_data
from analysis.hawkes_model import score_all_leads, compute_intensity, \
                                   conversion_probability, score_formula, \
                                   action_label, build_reason

# ── App setup ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="B2B Lead Scoring API",
    description="Hawkes Process-powered lead conversion scoring",
    version="1.0.0",
)

# ── Load data at startup ───────────────────────────────────────────────────

leads_df, events_df = generate_sample_data()
scored_df = score_all_leads(leads_df, events_df)
T_NOW = events_df['timestamp'].max()

# ── Schemas ───────────────────────────────────────────────────────────────

class ScoreRequest(BaseModel):
    lead_id: int

class ScoreResponse(BaseModel):
    lead_id:       int
    score:         float
    p_convert_7d:  float
    hawkes_lambda: float
    action:        str
    reason:        str
    deal_size:     int
    industry:      str
    company_size:  str
    days_since_touch: int

class LeadSummary(BaseModel):
    lead_id:      int
    score:        float
    p_convert_7d: float
    action:       str
    industry:     str
    deal_size:    int

# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "leads_loaded": len(leads_df), "scored": len(scored_df)}


@app.post("/score", response_model=ScoreResponse)
def score_lead(request: ScoreRequest):
    """
    Score a single lead by lead_id.

    Example request:
        POST /score
        {"lead_id": 123}

    Example response:
        {
          "lead_id": 123,
          "score": 87.3,
          "p_convert_7d": 0.31,
          "hawkes_lambda": 0.621,
          "action": "Call Now",
          "reason": "2 demos, 1 proposal(s)",
          "deal_size": 145000,
          "industry": "SaaS",
          "company_size": "Enterprise",
          "days_since_touch": 3
        }
    """
    lid = request.lead_id

    lead_row = leads_df[leads_df['lead_id'] == lid]
    if lead_row.empty:
        raise HTTPException(status_code=404, detail=f"lead_id {lid} not found")

    lead      = lead_row.iloc[0]
    lead_evts = events_df[events_df['lead_id'] == lid].sort_values('timestamp')

    # Recompute live intensity
    intensity   = compute_intensity(lead_evts, lead['industry'], T_NOW)
    p_conv      = conversion_probability(intensity)
    score       = score_formula(p_conv, lead['deal_size'])
    last_touch  = int((T_NOW - lead_evts['timestamp'].max()).days) \
                  if len(lead_evts) > 0 else 999

    n_demo     = int((lead_evts['event_type'] == 'demo').sum())
    n_proposal = int((lead_evts['event_type'] == 'proposal').sum())
    n_call     = int((lead_evts['event_type'] == 'call').sum())

    action = action_label(p_conv, lead['deal_size'], last_touch)
    reason = build_reason(n_demo, n_proposal, n_call, last_touch)

    return ScoreResponse(
        lead_id=lid,
        score=score,
        p_convert_7d=round(p_conv, 3),
        hawkes_lambda=round(intensity, 4),
        action=action,
        reason=reason,
        deal_size=int(lead['deal_size']),
        industry=lead['industry'],
        company_size=lead['company_size'],
        days_since_touch=last_touch,
    )


@app.get("/leads", response_model=list[LeadSummary])
def get_all_leads(
    action: Optional[str] = None,
    industry: Optional[str] = None,
    min_score: float = 0,
    limit: int = 50,
):
    """
    Get all scored leads, filtered and ranked by score.

    Query params:
      ?action=Call Now
      ?industry=SaaS
      ?min_score=30
      ?limit=20
    """
    df = scored_df.copy()
    if action:
        df = df[df['action'] == action]
    if industry:
        df = df[df['industry'] == industry]
    df = df[df['score'] >= min_score].head(limit)

    return [
        LeadSummary(
            lead_id=int(r.lead_id),
            score=r.score,
            p_convert_7d=r.p_convert_7d,
            action=r.action,
            industry=r.industry,
            deal_size=int(r.deal_size),
        )
        for _, r in df.iterrows()
    ]


if __name__ == '__main__':
    import uvicorn
    uvicorn.run("api.score_api:app", host="0.0.0.0", port=8000, reload=True)
