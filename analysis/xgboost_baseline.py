"""
analysis/xgboost_baseline.py
XGBoost Baseline Model — static features only
Used to compare AUC against Hawkes Process model.

Features: total_emails, total_calls, total_demos, total_proposals,
          days_since_touch, n_total_events, industry_enc, size_enc
Target  : converted (0/1)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    XGB_AVAILABLE = False


def build_features(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build static feature matrix from the scored dataframe.
    These are the features XGBoost sees — NO temporal sequence info.
    """
    df = scored_df.copy()

    le_ind  = LabelEncoder()
    le_size = LabelEncoder()
    df['industry_enc']  = le_ind.fit_transform(df['industry'])
    df['size_enc']      = le_size.fit_transform(df['company_size'])

    features = [
        'n_email', 'n_call', 'n_demo', 'n_proposal',
        'n_total_events', 'days_since_touch',
        'industry_enc', 'size_enc',
    ]
    # Replace 999 (no events) with -1 for tree models
    df['days_since_touch'] = df['days_since_touch'].replace(999, -1)

    X = df[features]
    y = df['converted']
    return X, y, features


def train_and_evaluate(scored_df: pd.DataFrame,
                       hawkes_probs: np.ndarray = None,
                       seed: int = 42):
    """
    Train XGBoost (or GBM fallback) and compare AUC with Hawkes model.

    Parameters
    ----------
    scored_df    : output of hawkes_model.score_all_leads()
    hawkes_probs : array of p_convert_7d from Hawkes model
    seed         : random state

    Returns
    -------
    dict with auc_xgb, auc_hawkes, report
    """
    X, y, features = build_features(scored_df)

    if y.nunique() < 2:
        print("Warning: only one class in target — skipping AUC comparison.")
        return {}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    if XGB_AVAILABLE:
        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=seed,
            verbosity=0,
        )
    else:
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
        )

    model.fit(X_train, y_train)
    xgb_probs_test = model.predict_proba(X_test)[:, 1]
    auc_xgb        = round(roc_auc_score(y_test, xgb_probs_test), 4)

    # Hawkes AUC on same test set
    auc_hawkes = None
    if hawkes_probs is not None:
        import pandas as pd
        hawkes_series = pd.Series(hawkes_probs, index=X.index)
        hawkes_test   = hawkes_series.loc[X_test.index].values
        auc_hawkes    = round(roc_auc_score(y_test, hawkes_test), 4)

    # Feature importance
    importances = dict(zip(features, model.feature_importances_.round(3)))

    report = {
        'auc_xgboost':      auc_xgb,
        'auc_hawkes':       auc_hawkes,
        'feature_importance': importances,
        'model':            model,
        'test_idx':         X_test.index,
    }
    return report


def print_comparison(report: dict):
    print("\n" + "=" * 52)
    print("  AUC COMPARISON: Hawkes vs XGBoost")
    print("=" * 52)
    print(f"  XGBoost AUC  : {report['auc_xgboost']}")
    if report['auc_hawkes']:
        print(f"  Hawkes AUC   : {report['auc_hawkes']}")
        winner = 'Hawkes' if report['auc_hawkes'] >= report['auc_xgboost'] else 'XGBoost'
        diff   = abs(report['auc_hawkes'] - report['auc_xgboost'])
        print(f"  Winner       : {winner} (+{diff:.4f})")
    print("\n  XGBoost Feature Importances:")
    for feat, imp in sorted(report['feature_importance'].items(),
                            key=lambda x: -x[1]):
        bar = '█' * int(imp * 30)
        print(f"    {feat:<22} {imp:.3f}  {bar}")
    print("=" * 52)


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.generate_data    import generate_sample_data
    from analysis.hawkes_model import score_all_leads

    leads, events = generate_sample_data()
    scored        = score_all_leads(leads, events)
    hawkes_probs  = scored['p_convert_7d'].values

    report = train_and_evaluate(scored, hawkes_probs)
    print_comparison(report)
