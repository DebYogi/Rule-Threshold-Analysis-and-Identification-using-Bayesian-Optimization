import pytest
import pandas as pd
import numpy as np
from aml_opt.sam_rules import SAMRulesEngine


def make_small_df():
    df = pd.DataFrame({
        'transaction_id': np.arange(10),
        'customer_id': [0,0,1,1,1,2,2,2,3,3],
        'amount': [100,200,5000,6000,7000,15000,16000,17000,200,300],
        'country_risk_score': [0.1,0.2,0.8,0.6,0.9,0.4,0.5,0.6,0.3,0.2],
        'customer_risk_score': np.random.rand(10),
        'transaction_type': ['payment']*10,
        'timestamp': [pd.Timestamp('2025-01-01') + pd.Timedelta(hours=i) for i in range(10)],
        'time_of_day': list(range(10)),
        'counterparty_id': [10,11,12,12,13,20,21,22,30,31],
        'is_pep': [0,0,0,0,1,0,0,0,0,0],
        'adverse_media': [0]*10
    })
    return df


def test_rule1_and_6_and_9():
    df = make_small_df()
    engine = SAMRulesEngine()
    masks = engine.evaluate(df)
    assert 'R1' in masks and 'R6' in masks and 'R9' in masks
    assert masks['R1'].dtype == bool


def test_rule2_count():
    df = make_small_df()
    engine = SAMRulesEngine({'rule2_count': {'default':1}, 'rule2_hours': {'default':2}})
    masks = engine.evaluate(df)
    assert 'R2' in masks
