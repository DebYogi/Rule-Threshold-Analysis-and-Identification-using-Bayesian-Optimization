import pytest
import pandas as pd
from aml_opt.data_generator import DataGenerator
from aml_opt.sam_rules import SAMRulesEngine
from aml_opt.evaluator import RuleEvaluator
from aml_opt.optimizer import BayesianOptimizer


def test_optimizer_smoke():
    gen = DataGenerator(n_transactions=2000, n_customers=500, seed=123)
    df = gen.generate_transactions()
    engine = SAMRulesEngine()
    evalr = RuleEvaluator()
    opt = BayesianOptimizer(engine, evalr, work_dir='.')
    history = opt.optimize(df, n_init=5, n_iter=3, parallel_batch=2)
    assert isinstance(history, list)
    assert len(history) >= 5
