"""Report generation helpers: produce comparison report and recommendations.

Enhanced to:
- produce a per-rule comparison CSV with deltas and summary statistics
- generate an HTML brief with prioritized recommendations
- accept tunable thresholds (precision/recall) and investigator capacity to make pragmatic suggestions
"""
import pandas as pd
import os
from typing import Optional


def generate_recommendations(per_before: pd.DataFrame, per_after: pd.DataFrame, out_dir: str,
                             min_precision: float = 0.2, min_recall: float = 0.3,
                             investigator_capacity: int = 5, alert_high_threshold: int = 500) -> pd.DataFrame:
    """Compare per-rule metrics before/after and produce recommendations.

    Args:
        per_before: per-rule DataFrame (index=rule_id)
        per_after: per-rule DataFrame (index=rule_id)
        out_dir: directory to write outputs
        min_precision: minimum acceptable precision per rule
        min_recall: minimum acceptable recall per rule
        investigator_capacity: number of investigators used to estimate acceptable workload
        alert_high_threshold: alerts/day value considered 'high' for workload

    Returns:
        DataFrame of recommendations (indexed by rule_id)
    """
    os.makedirs(out_dir, exist_ok=True)
    # align indices
    a = per_before.copy()
    b = per_after.copy()
    if 'rule_id' in a.columns:
        a = a.set_index('rule_id')
    if 'rule_id' in b.columns:
        b = b.set_index('rule_id')

    cmp = a.join(b, lsuffix='_before', rsuffix='_after', how='outer').fillna(0)
    # compute deltas and pct changes
    cmp['delta_TPR'] = cmp['TPR_after'] - cmp['TPR_before']
    cmp['delta_FPR'] = cmp['FPR_after'] - cmp['FPR_before']
    cmp['alerts_before'] = cmp.get('alerts_count_before', cmp.get('alerts_count', 0))
    cmp['precision_before'] = cmp.get('precision_before', cmp.get('precision', 0))
    cmp['precision_after'] = cmp.get('precision_after', cmp.get('precision', 0))
    cmp['recall_before'] = cmp.get('recall_before', cmp.get('recall', 0))
    cmp['recall_after'] = cmp.get('recall_after', cmp.get('recall', 0))

    recs = []
    for rid, row in cmp.iterrows():
        # basic metrics
        alerts = int(row.get('alerts_before', 0))
        p_before = float(row.get('precision_before', 0.0))
        r_before = float(row.get('recall_before', 0.0))
        d_tpr = float(row['delta_TPR'])
        d_fpr = float(row['delta_FPR'])

        # heuristic scoring: higher score -> higher priority to act
        score = 0.0
        # large false positive problems (high alerts and high FPR)
        score += max(0.0, (row.get('FPR_before', 0.0) - 0.02)) * (alerts + 1) * 2.0
        # low precision issues
        if p_before < min_precision:
            score += (min_precision - p_before) * (alerts + 1) * 3.0
        # low recall issues (we may want to loosen thresholds)
        if r_before < min_recall:
            score += (min_recall - r_before) * 100.0
        # recent regression in TPR
        score += max(0.0, -d_tpr) * 100.0
        # recent increase in FPR
        score += max(0.0, d_fpr) * 100.0

        # recommendation rules
        if p_before < min_precision and alerts > investigator_capacity * 50:
            recommendation = 'TIGHTEN threshold + add enrichment / rules-engine filters'
        elif p_before < min_precision and alerts <= investigator_capacity * 50:
            recommendation = 'TIGHTEN threshold or add enrichment (moderate workload)'
        elif r_before < min_recall and alerts < investigator_capacity * 20:
            recommendation = 'LOOSEN threshold to increase detection (low workload)'
        elif d_fpr > 0.02 and alerts > investigator_capacity * 20:
            recommendation = 'TIGHTEN threshold (FPR increased)'
        elif d_tpr < -0.02:
            recommendation = 'LOOSEN threshold (TPR decreased)'
        else:
            recommendation = 'RETAIN and monitor'

        recs.append({
            'rule_id': rid,
            'alerts_before': alerts,
            'precision_before': p_before,
            'recall_before': r_before,
            'delta_TPR': d_tpr,
            'delta_FPR': d_fpr,
            'priority_score': score,
            'recommendation': recommendation
        })

    rec_df = pd.DataFrame(recs).set_index('rule_id')
    rec_df = rec_df.sort_values('priority_score', ascending=False)

    # Save comparison CSV
    cmp_out = os.path.join(out_dir, 'per_rule_comparison.csv')
    cmp.to_csv(cmp_out)

    # Save recommendations CSV
    rec_out = os.path.join(out_dir, 'per_rule_recommendations.csv')
    rec_df.to_csv(rec_out)

    # Save a simple HTML brief (top 5) with human-friendly text
    html_out = os.path.join(out_dir, 'per_rule_recommendations.html')
    top5 = rec_df.head(5).reset_index()
    html_parts = [
        '<html><head><title>Per-Rule Recommendations</title></head><body>',
        '<h1>Per-Rule Recommendations (top 5)</h1>',
        top5.to_html(index=False, float_format='{:,.3f}'.format),
        '<h2>Notes</h2>',
        '<ul>',
        f'<li>Prioritize rules with high <b>priority_score</b>. Scores combine alert volume, regressions, and precision/recall shortfalls.</li>',
        f'<li>Suggested actions include tightening thresholds, adding enrichment rules (external signals), or loosening thresholds where detection is unacceptably low and workload allows.</li>',
        '</ul>',
        '</body></html>'
    ]
    with open(html_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_parts))

    return rec_df

