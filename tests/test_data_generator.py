import pytest
import pandas as pd
from aml_opt.data_generator import DataGenerator


def test_generate_transactions_small():
    gen = DataGenerator(n_transactions=1000, n_customers=200, seed=123)
    df = gen.generate_transactions()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1000
    assert 'label' in df.columns


def test_inject_patterns():
    gen = DataGenerator(n_transactions=500, n_customers=100, seed=123)
    df = gen.generate_transactions()
    df2 = gen.inject_patterns(df, intensity=0.1)
    assert 'label' in df2.columns
