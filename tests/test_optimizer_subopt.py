import os
import pandas as pd
from aml_opt.optimizer import BayesianOptimizer
from aml_opt.data_generator import DataGenerator
from aml_opt.sam_rules import SAMRulesEngine
from aml_opt.evaluator import RuleEvaluator


def test_sub_optimize_rule_returns_valid_candidate(tmp_path):
    # small synthetic dataset
    gen = DataGenerator(n_transactions=2000, n_customers=500, seed=123)
    df = gen.generate_transactions()
    df = gen.inject_patterns(df, intensity=0.05)

    engine = SAMRulesEngine()
    evalr = RuleEvaluator(max_alerts_per_day=1000, min_precision_per_rule=0.2, investigators=5)
    opt = BayesianOptimizer(engine, evalr, work_dir=str(tmp_path))

    # run a small optimize to populate history
    _ = opt.optimize(df, n_init=6, n_iter=2, batch=2)

    # pick a rule that exists
    defaults = engine.default_thresholds()
    rule_id = next(iter(defaults.keys()))

    candidate = opt.sub_optimize_rule(df, rule_id, n_iter=2, n_samples=40, min_precision=0.0, min_recall=0.0)
    # candidate should be either None or a dict containing rule_id
    assert (candidate is None) or (isinstance(candidate, dict) and rule_id in candidate)


def test_enforce_per_rule_constraints_creates_files(tmp_path):
    gen = DataGenerator(n_transactions=2000, n_customers=500, seed=123)
    df = gen.generate_transactions()
    df = gen.inject_patterns(df, intensity=0.05)

    engine = SAMRulesEngine()
    evalr = RuleEvaluator(max_alerts_per_day=1000, min_precision_per_rule=0.2, investigators=5)
    opt = BayesianOptimizer(engine, evalr, work_dir=str(tmp_path))
    _ = opt.optimize(df, n_init=6, n_iter=2, batch=2)

    # target a constraint for a rule
    defaults = engine.default_thresholds()
    rule_id = next(iter(defaults.keys()))
    per_rule_constraints = {rule_id: {'min_precision': 0.2, 'min_recall': 0.0}}

    results = opt.enforce_per_rule_constraints(df, per_rule_constraints, n_iter=2, n_samples=40)
    # ensure files exist
    assert os.path.exists(os.path.join(str(tmp_path), 'per_rule_subopt.json'))
    assert os.path.exists(os.path.join(str(tmp_path), 'per_rule_subopt.csv'))
    assert isinstance(results, dict)
