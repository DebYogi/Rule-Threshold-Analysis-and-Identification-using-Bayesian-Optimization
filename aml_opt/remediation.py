"""Remediation helpers: apply heuristic policy-based adjustments to rule thresholds.

This module provides a small, auditable set of heuristics to transform recommendations
into threshold adjustments that can be suggested or applied automatically.
"""
from typing import Dict, Any
import json
import os


def apply_recommendations_to_engine(rules_engine, recommendations, out_dir: str = '.', tighten_factor: float = 1.2, loosen_factor: float = 0.8):
    """Apply recommendations DataFrame to a rules engine's thresholds.

    Args:
        rules_engine: an instance of SAMRulesEngine (must expose .thresholds dict)
        recommendations: pd.DataFrame indexed by rule_id with 'recommendation'
        out_dir: where to save recommended_thresholds.json
        tighten_factor: multiply numeric threshold by this factor when tightening
        loosen_factor: multiply numeric threshold by this factor when loosening

    Returns:
        dict: recommended thresholds (not applied unless the caller assigns them)
    """
    recommended = dict(rules_engine.thresholds)
    for rid, row in recommendations.iterrows():
        rec = str(row.get('recommendation', '')).upper()
        if rid not in recommended:
            # skip unknown rules
            continue
        val = recommended[rid]
        try:
            # Support case where threshold is a numeric scalar
            if isinstance(val, (int, float)):
                if 'TIGHTEN' in rec:
                    recommended[rid] = type(val)(val * tighten_factor)
                elif 'LOOSEN' in rec:
                    recommended[rid] = type(val)(val * loosen_factor)
                # else: retain
                continue

            # Support case where threshold is a dict like {'default': 50, 'range': (lo, hi)}
            if isinstance(val, dict) and 'default' in val:
                cur = val['default']
                new = cur
                if 'TIGHTEN' in rec:
                    new = cur * tighten_factor
                elif 'LOOSEN' in rec:
                    new = cur * loosen_factor
                # enforce range if present
                rng = val.get('range')
                try:
                    if rng and isinstance(rng, (list, tuple)) and len(rng) >= 2:
                        lo, hi = rng[0], rng[1]
                        new = max(min(new, hi), lo)
                except Exception:
                    pass
                # preserve integer types when appropriate
                if isinstance(cur, int):
                    new = int(round(new))
                val = dict(val)
                val['default'] = new
                recommended[rid] = val
        except Exception:
            # if conversion failed, skip adjustment for that rule
            continue
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'recommended_thresholds.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(recommended, f, indent=2)
    return recommended
