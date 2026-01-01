import os
import pandas as pd
from aml_opt.reports import generate_recommendations


def test_generate_recommendations_creates_files(tmp_path):
    # Load example baseline and optimized CSVs from repo results
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    res_dir = os.path.join(repo_root, 'results')
    before = pd.read_csv(os.path.join(res_dir, 'per_rule_baseline.csv'))
    after = pd.read_csv(os.path.join(res_dir, 'per_rule_optimized.csv'))

    out = tmp_path / 'out'
    out.mkdir()
    rec_df = generate_recommendations(before, after, str(out))

    # Assert outputs exist
    assert (out / 'per_rule_comparison.csv').exists()
    assert (out / 'per_rule_recommendations.csv').exists()
    assert (out / 'per_rule_recommendations.html').exists()

    # Basic DataFrame checks
    assert 'priority_score' in rec_df.columns
    assert 'recommendation' in rec_df.columns
    # recommendations should be non-empty
    assert len(rec_df) > 0
