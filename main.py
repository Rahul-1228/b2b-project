"""
╔══════════════════════════════════════════════════════╗
║   B2B Lead Scoring with Hawkes Process               ║
║   Business Analytics Major Project                   ║
║                                                      ║
║   Run:  python main.py                               ║
║   API:  uvicorn api.score_api:app --reload           ║
║   UI:   streamlit run dashboard.py                   ║
╚══════════════════════════════════════════════════════╝
"""

import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

from data.generate_data         import generate_sample_data
from analysis.hawkes_model      import score_all_leads
from analysis.xgboost_baseline  import train_and_evaluate, print_comparison
from analysis.backtest          import run_backtest, print_backtest
from visuals.charts             import (plot_seaborn_overview, plot_roc_curves,
                                        plot_plotly_dashboard, plot_backtest)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("\n" + "=" * 56)
    print("  B2B LEAD SCORING — HAWKES PROCESS")
    print("  Business Analytics Major Project")
    print("=" * 56)

    # ── Step 1: Generate Data ──────────────────────────────────
    print("\n[1/6] Generating synthetic CRM data...")
    leads_df, events_df = generate_sample_data()
    print(f"      Leads  : {len(leads_df):,}")
    print(f"      Events : {len(events_df):,}")
    print(f"      Range  : {events_df['timestamp'].min().date()} "
          f"to {events_df['timestamp'].max().date()}")

    # ── Step 2: Hawkes Scoring ─────────────────────────────────
    print("\n[2/6] Computing Hawkes λ(t) and scoring all leads...")
    scored_df = score_all_leads(leads_df, events_df)

    print("\n  Top 10 Leads by Hawkes Score:")
    print(scored_df[['lead_id', 'industry', 'company_size',
                      'score', 'p_convert_7d', 'deal_size', 'action']]
          .head(10).to_string(index=True))

    print(f"\n  Call Now        : {(scored_df['action'] == 'Call Now').sum()}")
    print(f"  Urgent/Decaying : {scored_df['action'].str.contains('Urgent').sum()}")
    print(f"  Nurture         : {(scored_df['action'] == 'Nurture').sum()}")

    # ── Step 3: XGBoost Comparison ────────────────────────────
    print("\n[3/6] Training XGBoost baseline & comparing AUC...")
    hawkes_probs = scored_df['p_convert_7d'].values
    auc_report   = train_and_evaluate(scored_df, hawkes_probs)
    if auc_report:
        print_comparison(auc_report)

    # ── Step 4: Backtest ───────────────────────────────────────
    print("\n[4/6] Running backtest simulation (top 20% vs random 20%)...")
    backtest = run_backtest(scored_df)
    print_backtest(backtest)

    # ── Step 5: Charts ─────────────────────────────────────────
    print("\n[5/6] Generating charts...")
    plot_seaborn_overview(
        scored_df,
        save_path=os.path.join(OUTPUT_DIR, 'hawkes_overview.png')
    )
    plot_roc_curves(
        scored_df,
        auc_report=auc_report if auc_report else None,
        save_path=os.path.join(OUTPUT_DIR, 'roc_curves.png')
    )
    plot_backtest(
        backtest,
        save_path=os.path.join(OUTPUT_DIR, 'backtest_revenue.png')
    )
    plot_plotly_dashboard(
        scored_df,
        backtest_result=backtest,
        save_path=os.path.join(OUTPUT_DIR, 'lead_scoring_dashboard.html')
    )

    # ── Step 6: Export CSVs ────────────────────────────────────
    print("\n[6/6] Exporting CSV files...")
    scored_df.to_csv(os.path.join(OUTPUT_DIR, 'scored_leads.csv'), index=True)
    events_df.to_csv(os.path.join(OUTPUT_DIR, 'events.csv'), index=False)
    leads_df.to_csv(os.path.join(OUTPUT_DIR,  'leads.csv'), index=False)
    print("      scored_leads.csv, events.csv, leads.csv")

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 56)
    print("  ALL DONE — Output files in outputs/ folder:")
    print("=" * 56)
    print("  outputs/hawkes_overview.png          (4-panel chart)")
    print("  outputs/roc_curves.png               (Hawkes vs XGBoost)")
    print("  outputs/backtest_revenue.png         (revenue uplift)")
    print("  outputs/lead_scoring_dashboard.html  (interactive Plotly)")
    print("  outputs/scored_leads.csv             (all 200 scored leads)")
    print("  outputs/events.csv                   (event log)")
    print("  outputs/leads.csv                    (lead master)")
    print()
    print("  To start the API:       uvicorn api.score_api:app --reload")
    print("  To start the Streamlit: streamlit run dashboard.py")
    print("=" * 56 + "\n")


if __name__ == '__main__':
    main()
