import pytest
import numpy as np
import pandas as pd
from aml_opt.evaluator import RuleEvaluator


def test_evaluator_basic():
    df = pd.DataFrame({'label':[1,0,1,0], 'timestamp':[pd.Timestamp('2025-01-01')]*4})
    masks = {'R1': np.array([1,0,0,1], dtype=bool)}
    evalr = RuleEvaluator(max_alerts_per_day=100)
    per = evalr.evaluate_per_rule(masks, df)
    agg = evalr.evaluate_aggregated(masks, df)
    assert 'R1' in per.index
    assert isinstance(agg['TPR'], float)
