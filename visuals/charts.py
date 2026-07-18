"""
visuals/charts.py
Generates all charts for the B2B Lead Scoring project:
  1. Seaborn — score distribution + Hawkes intensity scatter
  2. Seaborn — AUC comparison ROC curves
  3. Plotly  — interactive lead scoring dashboard
  4. Plotly  — backtest revenue bar chart
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

COLORS = {
    'teal':   '#1D9E75',
    'blue':   '#185FA5',
    'amber':  '#BA7517',
    'red':    '#D85A30',
    'purple': '#7F77DD',
    'gray':   '#888780',
}
ACTION_COLORS = {
    'Call Now':          '#1D9E75',
    'Urgent - Decaying': '#D85A30',
    'Nurture':           '#888780',
}
ALPHA_VALUES = {
    'email_sent': 0.15,
    'call':       0.30,
    'demo':       0.60,
    'proposal':   0.80,
}


# ── Chart 1: Seaborn Overview ─────────────────────────────────────────────

def plot_seaborn_overview(scored_df: pd.DataFrame, save_path: str = None):
    """
    2x2 Seaborn figure:
    - Score distribution by action
    - Hawkes intensity vs P(convert)
    - Deal size by segment
    - α excitation bar chart
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('B2B Lead Scoring — Hawkes Process Analysis',
                 fontsize=15, fontweight='bold', y=1.02)

    # ── Panel 1: Score distribution by action ──
    ax = axes[0, 0]
    for action, color in ACTION_COLORS.items():
        subset = scored_df[scored_df['action'] == action]['score']
        ax.hist(subset, bins=20, alpha=0.7, color=color, label=action, edgecolor='white')
    ax.set_title('Score Distribution by Action', fontsize=11, pad=8)
    ax.set_xlabel('Hawkes Score (0–100)')
    ax.set_ylabel('Number of Leads')
    ax.legend(fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3)

    # ── Panel 2: Hawkes intensity vs P(convert) ──
    ax = axes[0, 1]
    colors_mapped = scored_df['action'].map(ACTION_COLORS).fillna('#888780')
    scatter = ax.scatter(
        scored_df['hawkes_intensity'],
        scored_df['p_convert_7d'] * 100,
        c=colors_mapped,
        alpha=0.7, s=60, edgecolors='white', linewidths=0.5
    )
    ax.set_title('Hawkes λ(t) vs P(convert 7d)', fontsize=11, pad=8)
    ax.set_xlabel('Hawkes Intensity λ(t)')
    ax.set_ylabel('P(Convert in 7 days) %')
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.4, label='λ=0.5')
    ax.axhline(y=15,  color=COLORS['teal'], linestyle='--', alpha=0.4, label='P=15% threshold')
    ax.legend(fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3)

    # ── Panel 3: Deal size by segment ──
    ax = axes[1, 0]
    seg_order = ['SMB', 'Mid-Market', 'Enterprise']
    seg_colors = [COLORS['gray'], COLORS['amber'], COLORS['teal']]
    medians = [scored_df[scored_df['company_size'] == s]['deal_size'].median() / 1000
               for s in seg_order]
    bars = ax.bar(seg_order, medians, color=seg_colors, edgecolor='white', width=0.5)
    for bar, val in zip(bars, medians):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'${val:.0f}K', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title('Median Deal Size by Segment', fontsize=11, pad=8)
    ax.set_ylabel('Median Deal Size ($K)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')

    # ── Panel 4: Hawkes α excitation by event type ──
    ax = axes[1, 1]
    et_colors = [COLORS['gray'], COLORS['blue'], COLORS['teal'], COLORS['amber']]
    bars = ax.bar(list(ALPHA_VALUES.keys()), list(ALPHA_VALUES.values()),
                  color=et_colors, edgecolor='white', width=0.5)
    for bar, val in zip(bars, ALPHA_VALUES.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'α={val}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title('Hawkes α (Excitation) by Event Type\nHigher α = more impact on conversion',
                 fontsize=11, pad=8)
    ax.set_ylabel('α (excitation jump size)')
    ax.set_ylim(0, 1.0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Chart saved → {save_path}")
    plt.show()


# ── Chart 2: ROC Curve Comparison ────────────────────────────────────────

def plot_roc_curves(scored_df: pd.DataFrame,
                    auc_report: dict = None,
                    save_path: str = None):
    """Plot ROC curves for Hawkes vs XGBoost."""
    from sklearn.metrics import roc_curve, roc_auc_score

    y_true        = scored_df['converted'].values
    hawkes_scores = scored_df['p_convert_7d'].values

    fpr_h, tpr_h, _ = roc_curve(y_true, hawkes_scores)
    auc_h            = roc_auc_score(y_true, hawkes_scores)

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.plot(fpr_h, tpr_h, color=COLORS['teal'], linewidth=2.2,
            label=f'Hawkes Process (AUC = {auc_h:.3f})')

    if auc_report and auc_report.get('model'):
        model    = auc_report['model']
        test_idx = auc_report['test_idx']
        from analysis.xgboost_baseline import build_features
        X, y, _ = build_features(scored_df)
        X_test  = X.loc[test_idx]
        y_test  = y.loc[test_idx]
        xgb_p   = model.predict_proba(X_test)[:, 1]
        fpr_x, tpr_x, _ = roc_curve(y_test, xgb_p)
        auc_x   = roc_auc_score(y_test, xgb_p)
        ax.plot(fpr_x, tpr_x, color=COLORS['blue'], linewidth=2.2,
                linestyle='--', label=f'XGBoost Baseline (AUC = {auc_x:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random (AUC = 0.500)')
    ax.set_title('ROC Curve — Hawkes vs XGBoost Baseline', fontsize=12, pad=10)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ROC chart saved → {save_path}")
    plt.show()


# ── Chart 3: Plotly Interactive Dashboard ────────────────────────────────

def plot_plotly_dashboard(scored_df: pd.DataFrame,
                          backtest_result: dict = None,
                          save_path: str = None):
    """Full interactive Plotly dashboard."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Lead Score vs P(Convert 7d)',
            'Score Distribution by Industry',
            'Hawkes α — Excitation by Event Type',
            'Pipeline Value by Action',
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12,
    )

    # ── Panel 1: Scatter score vs p_convert ──
    for action, color in ACTION_COLORS.items():
        sub = scored_df[scored_df['action'] == action]
        fig.add_trace(go.Scatter(
            x=sub['p_convert_7d'] * 100,
            y=sub['score'],
            mode='markers',
            name=action,
            marker=dict(color=color, size=7, opacity=0.75),
            text=[f"Lead {r.lead_id}<br>{r.industry} · {r.company_size}<br>"
                  f"Deal: ${r.deal_size:,}<br>Reason: {r.reason}"
                  for _, r in sub.iterrows()],
            hoverinfo='text',
        ), row=1, col=1)
    fig.add_hline(y=50,  line_dash='dot', line_color='gray', opacity=0.4, row=1, col=1)
    fig.add_vline(x=15,  line_dash='dot', line_color='gray', opacity=0.4, row=1, col=1)

    # ── Panel 2: Box plot by industry ──
    for ind, color in zip(
        ['SaaS', 'FinTech', 'Healthcare', 'Manufacturing', 'Retail'],
        [COLORS['teal'], COLORS['blue'], COLORS['purple'], COLORS['amber'], COLORS['red']]
    ):
        sub = scored_df[scored_df['industry'] == ind]
        fig.add_trace(go.Box(
            y=sub['score'], name=ind,
            marker_color=color, showlegend=False,
            boxmean='sd',
        ), row=1, col=2)

    # ── Panel 3: Alpha bar ──
    fig.add_trace(go.Bar(
        x=list(ALPHA_VALUES.keys()),
        y=list(ALPHA_VALUES.values()),
        marker_color=[COLORS['gray'], COLORS['blue'], COLORS['teal'], COLORS['amber']],
        text=[f"α={v}" for v in ALPHA_VALUES.values()],
        textposition='outside',
        showlegend=False,
    ), row=2, col=1)

    # ── Panel 4: Pipeline by action ──
    pipeline = scored_df.groupby('action')['deal_size'].sum().reset_index()
    pipeline['deal_size_k'] = pipeline['deal_size'] / 1000
    fig.add_trace(go.Bar(
        x=pipeline['action'],
        y=pipeline['deal_size_k'],
        marker_color=[ACTION_COLORS.get(a, '#888780') for a in pipeline['action']],
        text=[f"${v:.0f}K" for v in pipeline['deal_size_k']],
        textposition='outside',
        showlegend=False,
    ), row=2, col=2)

    fig.update_layout(
        title=dict(
            text='<b>B2B Lead Scoring — Hawkes Process Dashboard</b><br>'
                 '<sup>Jan–Aug 2024 · 200 leads · Hover for details</sup>',
            font=dict(size=15), x=0.5, xanchor='center',
        ),
        height=700,
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(title='Action', x=1.01, y=1.0, font=dict(size=11)),
        font=dict(family='Arial', size=11),
        margin=dict(t=100, b=60, l=60, r=140),
    )
    fig.update_xaxes(title_text='P(Convert 7d) %', row=1, col=1)
    fig.update_yaxes(title_text='Hawkes Score',    row=1, col=1)
    fig.update_yaxes(title_text='Score',            row=1, col=2)
    fig.update_yaxes(title_text='α (excitation)',   row=2, col=1, range=[0, 1.0])
    fig.update_yaxes(title_text='Pipeline ($K)',    row=2, col=2)

    if save_path:
        fig.write_html(save_path)
        print(f"  Plotly dashboard saved → {save_path}")
    fig.show()


# ── Chart 4: Backtest bar ─────────────────────────────────────────────────

def plot_backtest(backtest_result: dict, save_path: str = None):
    """Revenue comparison bar chart for backtest."""
    labels = ['Hawkes-Ranked\n(Top 20%)', 'Random\n(20%)']
    values = [backtest_result['rev_hawkes'] / 1000,
              backtest_result['rev_random'] / 1000]
    colors = [COLORS['teal'], COLORS['gray']]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=colors, edgecolor='white', width=0.45)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'${val:.0f}K', ha='center', va='bottom', fontsize=11, fontweight='bold')

    uplift = backtest_result['uplift_pct']
    ax.set_title(f'Backtest — Hawkes vs Random Calling\nUplift: +{uplift:.1f}% revenue',
                 fontsize=12, pad=10)
    ax.set_ylabel('Revenue Captured ($K)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Backtest chart saved → {save_path}")
    plt.show()
