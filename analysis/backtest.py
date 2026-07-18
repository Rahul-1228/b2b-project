"""
analysis/backtest.py
Backtest Simulation — Revenue Uplift

Question: If reps ONLY called the top 20% of leads by Hawkes score
          instead of random 20%, what % more revenue would they capture?
"""

import numpy as np
import pandas as pd


def run_backtest(scored_df: pd.DataFrame,
                 top_pct: float = 0.20,
                 seed: int = 42) -> dict:
    """
    Simulates two calling strategies:

    Strategy A — Hawkes-ranked (top N by score)
    Strategy B — Random N leads

    For each strategy, revenue = Σ deal_size * converted for called leads.

    Parameters
    ----------
    scored_df : output of hawkes_model.score_all_leads()
    top_pct   : fraction of leads to call (default 20%)
    seed      : random state for reproducible random baseline

    Returns
    -------
    dict with uplift stats and per-strategy DataFrames
    """
    np.random.seed(seed)
    n_total = len(scored_df)
    n_call  = max(1, int(n_total * top_pct))

    # Strategy A: Top N by Hawkes score
    top_hawkes = scored_df.nlargest(n_call, 'score')

    # Strategy B: Random N
    random_idx = np.random.choice(scored_df.index, size=n_call, replace=False)
    top_random = scored_df.loc[random_idx]

    rev_hawkes = (top_hawkes['deal_size'] * top_hawkes['converted']).sum()
    rev_random = (top_random['deal_size'] * top_random['converted']).sum()
    rev_total  = (scored_df['deal_size'] * scored_df['converted']).sum()

    uplift_abs = rev_hawkes - rev_random
    uplift_pct = ((rev_hawkes - rev_random) / max(rev_random, 1)) * 100

    conv_hawkes = top_hawkes['converted'].mean() * 100
    conv_random = top_random['converted'].mean() * 100

    return {
        'n_leads_called':   n_call,
        'top_pct':          top_pct,
        'rev_hawkes':       int(rev_hawkes),
        'rev_random':       int(rev_random),
        'rev_total':        int(rev_total),
        'uplift_abs':       int(uplift_abs),
        'uplift_pct':       round(uplift_pct, 1),
        'conv_rate_hawkes': round(conv_hawkes, 1),
        'conv_rate_random': round(conv_random, 1),
        'top_hawkes_df':    top_hawkes,
        'top_random_df':    top_random,
    }


def print_backtest(result: dict):
    print("\n" + "=" * 52)
    print("  BACKTEST SIMULATION — Revenue Uplift")
    print("=" * 52)
    print(f"  Leads called  : top {result['top_pct']*100:.0f}%  ({result['n_leads_called']} leads)")
    print(f"  Total pipeline: ${result['rev_total']:>10,.0f}")
    print()
    print(f"  Strategy A — Hawkes-ranked:")
    print(f"    Revenue captured : ${result['rev_hawkes']:>9,.0f}")
    print(f"    Conversion rate  : {result['conv_rate_hawkes']}%")
    print()
    print(f"  Strategy B — Random:")
    print(f"    Revenue captured : ${result['rev_random']:>9,.0f}")
    print(f"    Conversion rate  : {result['conv_rate_random']}%")
    print()
    print(f"  Uplift (A vs B)   : +${result['uplift_abs']:,.0f}  ({result['uplift_pct']:+.1f}%)")
    print("=" * 52)


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.generate_data    import generate_sample_data
    from analysis.hawkes_model import score_all_leads

    leads, events = generate_sample_data()
    scored        = score_all_leads(leads, events)
    result        = run_backtest(scored)
    print_backtest(result)
