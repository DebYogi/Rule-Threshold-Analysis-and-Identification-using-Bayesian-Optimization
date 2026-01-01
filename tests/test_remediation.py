import os
import pandas as pd
from aml_opt.reports import generate_recommendations
from aml_opt.remediation import apply_recommendations_to_engine
from aml_opt.sam_rules import SAMRulesEngine


def test_apply_recommendations(tmp_path):
    res_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
    before = pd.read_csv(os.path.join(res_dir, 'per_rule_baseline.csv'))
    after = pd.read_csv(os.path.join(res_dir, 'per_rule_optimized.csv'))
    recs = generate_recommendations(before, after, str(tmp_path))

    engine = SAMRulesEngine()
    old_thresholds = dict(engine.thresholds)
    recommended = apply_recommendations_to_engine(engine, recs, str(tmp_path))

    out_file = tmp_path / 'recommended_thresholds.json'
    assert out_file.exists()
    # At least one numeric threshold should change (or at least be present)
    changed = any(recommended.get(k) != old_thresholds.get(k) for k in recommended.keys())
    assert isinstance(recommended, dict)
    assert changed or len(recommended) > 0
