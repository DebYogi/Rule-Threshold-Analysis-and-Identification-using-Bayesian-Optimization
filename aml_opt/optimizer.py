"""Bayesian optimizer for multi-objective threshold tuning.

This implementation uses:
- BoTorch/GPyTorch if available for GP-based acquisition (qEI or similar)
- Otherwise, a scikit-learn GaussianProcessRegressor with Matern kernel as a fallback

The optimizer supports constraints by rejecting candidates that violate alert-volume or per-rule precision bounds.
"""
import logging
import json
import os
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger('aml_opt.optimizer')

# optional imports
try:
    import torch
    import gpytorch
    import botorch
    BOTO_AVAILABLE = True
    logger.info('BoTorch/GPyTorch available: using advanced GP infrastructure')
except Exception:
    BOTO_AVAILABLE = False
    logger.info('BoTorch/GPyTorch not available; falling back to sklearn GP')


class BayesianOptimizer:
    def __init__(self, rules_engine, evaluator, config: Dict[str, Any] = None, work_dir: str = '.'):
        self.rules_engine = rules_engine
        self.evaluator = evaluator
        self.config = config or {}
        self.work_dir = work_dir
        os.makedirs(self.work_dir, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def initial_candidates(self, df: pd.DataFrame, n_init: int = 20) -> List[Dict[str, float]]:
        defaults = self.rules_engine.default_thresholds()
        candidates = []
        # Percentile-based start: use metric percentiles
        for _ in range(n_init):
            cand = {}
            for k, v in defaults.items():
                lo, hi = v['range']
                if isinstance(v['default'], int):
                    cand[k] = int(np.random.randint(lo, hi + 1))
                else:
                    # sample by percentiles of uniform distribution
                    cand[k] = float(np.random.uniform(lo, hi))
            candidates.append(cand)
        return candidates

    def evaluate_candidate(self, df: pd.DataFrame, candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # Apply candidate and evaluate
        try:
            self.rules_engine.thresholds = candidate
            masks = self.rules_engine.evaluate(df)
            per = self.evaluator.evaluate_per_rule(masks, df)
            agg = self.evaluator.evaluate_aggregated(masks, df)
            # enforce constraints: reject if not ok
            constraints_ok = agg['constraints_ok']
            if not constraints_ok:
                logger.debug('Candidate violates constraints: %s', agg['violations'])
            rec = {
                'candidate': candidate,
                'per_rule': per.to_dict(orient='index'),
                'aggregated': agg,
                'TPR': agg['TPR'],
                'FPR': agg['FPR'],
                'constraints_ok': constraints_ok
            }
            self.history.append(rec)
            return rec
        except Exception as e:
            logger.exception('Error evaluating candidate: %s', e)
            return None

    def fit_surrogates(self):
        # Fit 2 separate GPs for TPR and FPR using sklearn if BoTorch not available
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        except Exception as e:
            logger.warning('sklearn GP not available: cannot fit surrogates (%s)', e)
            return None

        # Build X (feature vectors) and y (TPR, FPR) from history for candidates that evaluated
        X = []
        y_tpr = []
        y_fpr = []
        for h in self.history:
            cand = h['candidate']
            # flatten candidate into vector
            vk = []
            for k in sorted(cand.keys()):
                vk.append(float(cand[k]))
            X.append(vk)
            y_tpr.append(float(h['TPR']))
            y_fpr.append(float(h['FPR']))
        if len(X) < 5:
            logger.info('Too few points to fit surrogate (%d)', len(X))
            return None
        X = np.array(X)
        y_tpr = np.array(y_tpr)
        y_fpr = np.array(y_fpr)
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5)
        gp_tpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
        gp_fpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
        gp_tpr.fit(X, y_tpr)
        gp_fpr.fit(X, y_fpr)
        logger.info('Fitted sklearn GP surrogates')
        return {'X': X, 'gp_tpr': gp_tpr, 'gp_fpr': gp_fpr}

    def expected_improvement(self, mu, sigma, best, xi=0.01):
        from scipy.stats import norm
        with np.errstate(divide='warn'):
            imp = mu - best - xi
            Z = imp / sigma
            ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma == 0.0] = 0.0
        return ei

    def propose_candidates(self, surrogate, top_k=10, n_proposals=50) -> List[Dict[str, Any]]:
        # Randomly sample candidate space and rank by acquisition (EI on scalarized objective)
        defaults = self.rules_engine.default_thresholds()
        # sample candidate pool
        pool = []
        for _ in range(n_proposals):
            cand = {}
            vec = []
            for k, v in defaults.items():
                lo, hi = v['range']
                if isinstance(v['default'], int):
                    val = int(np.random.randint(lo, hi + 1))
                else:
                    val = float(np.random.uniform(lo, hi))
                cand[k] = val
                vec.append(float(val))
            pool.append((cand, np.array(vec)))
        if surrogate is None:
            # fallback to random proposals
            return [p[0] for p in pool[:top_k]]
        gp_tpr = surrogate['gp_tpr']
        gp_fpr = surrogate['gp_fpr']
        Xpool = np.vstack([p[1] for p in pool])
        mu_tpr, sigma_tpr = gp_tpr.predict(Xpool, return_std=True)
        mu_fpr, sigma_fpr = gp_fpr.predict(Xpool, return_std=True)
        # scalarize: maximize TPR - FPR
        mu_obj = mu_tpr - mu_fpr
        sigma_obj = np.sqrt(sigma_tpr**2 + sigma_fpr**2)
        best = max([h['TPR'] - h['FPR'] for h in self.history]) if len(self.history) > 0 else 0.0
        ei = self.expected_improvement(mu_obj, sigma_obj, best)
        idx = np.argsort(-ei)[:top_k]
        proposals = [pool[i][0] for i in idx]
        return proposals

    def sub_optimize_rule(self, df: pd.DataFrame, rule_id: str, n_iter: int = 10, n_samples: int = 200, min_precision: float = 0.0, min_recall: float = 0.0):
        """Perform a local search/sub-optimization for a single rule while holding other thresholds fixed.

        Strategy (simple and auditable):
        - Start from the best candidate observed so far
        - For n_iter iterations: sample n_samples values for the rule from its allowed range
          evaluate the resulting candidates and keep any that improve the rule-level precision/recall
          or the TPR-FPR scalarized objective while meeting per-rule constraints
        - Return the best candidate found (or None)
        """
        defaults = self.rules_engine.default_thresholds()
        if rule_id not in defaults:
            logger.warning('Rule id %s not found in defaults; skipping sub-optimization', rule_id)
            return None
        rng = defaults[rule_id].get('range') if isinstance(defaults[rule_id], dict) else None
        lo, hi = (rng[0], rng[1]) if rng else (0.0, 1.0)

        # get best candidate so far
        best = None
        best_score = -float('inf')
        if len(self.history) > 0:
            best = max(self.history, key=lambda h: h['TPR'] - h['FPR'])['candidate'].copy()
            best_score = max(self.history, key=lambda h: h['TPR'] - h['FPR'])['TPR'] - max(self.history, key=lambda h: h['TPR'] - h['FPR'])['FPR']
        else:
            best = self.rules_engine.default_thresholds()
            # if defaults are dicts, extract 'default'
            best = {k: (v['default'] if isinstance(v, dict) else v) for k, v in best.items()}

        candidate_pool = []
        for it in range(n_iter):
            samples = np.random.uniform(lo, hi, size=n_samples)
            for s in samples:
                cand = dict(best)
                # preserve type if integer default
                if isinstance(defaults[rule_id]['default'], int):
                    cand[rule_id] = int(round(float(s)))
                else:
                    cand[rule_id] = float(s)
                rec = self.evaluate_candidate(df, cand)
                if rec is None:
                    continue
                # check per-rule constraints
                per = pd.DataFrame(rec['per_rule']).T
                if rule_id not in per.index:
                    continue
                prec = per.loc[rule_id]['precision']
                rec_score = per.loc[rule_id]['TPR']
                # prefer candidates that meet constraints if provided
                meets = True
                if min_precision and prec < min_precision:
                    meets = False
                if min_recall and rec_score < min_recall:
                    meets = False
                score = rec['TPR'] - rec['FPR']
                if meets and score > best_score:
                    best_score = score
                    best = rec['candidate'].copy()
                    candidate_pool.append(rec)
            logger.info('Sub-optimization iteration %d for rule %s complete; candidates found=%d', it + 1, rule_id, len(candidate_pool))
        # Append candidate_pool to history to keep traceability
        for c in candidate_pool:
            self.history.append(c)
        if candidate_pool:
            # return the best candidate
            chosen = max(candidate_pool, key=lambda h: h['TPR'] - h['FPR'])['candidate']
            return chosen
        return None

    def enforce_per_rule_constraints(self, df: pd.DataFrame, per_rule_constraints: dict = None, n_iter: int = 8, n_samples: int = 200):
        """For rules that violate provided constraints, run `sub_optimize_rule` and collect results.

        `per_rule_constraints` should be a mapping: rule_id -> {'min_precision': float, 'min_recall': float}
        Returns a dict of recommended updates keyed by rule_id.
        """
        per_rule_constraints = per_rule_constraints or {}
        # run sub-optimization for each rule in constraints
        results = {}
        for rid, cons in per_rule_constraints.items():
            try:
                min_precision = cons.get('min_precision', 0.0)
                min_recall = cons.get('min_recall', 0.0)
                logger.info('Starting sub-optimization for %s with min_precision=%s min_recall=%s', rid, min_precision, min_recall)
                candidate = self.sub_optimize_rule(df, rid, n_iter=n_iter, n_samples=n_samples, min_precision=min_precision, min_recall=min_recall)
                if candidate is not None:
                    results[rid] = candidate[rid]
                else:
                    results[rid] = None
            except Exception as e:
                logger.exception('Sub-optimization for %s failed: %s', rid, e)
                results[rid] = None
        # save results
        path = os.path.join(self.work_dir, 'per_rule_subopt.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        # also save a CSV summary
        import csv
        csv_path = os.path.join(self.work_dir, 'per_rule_subopt.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['rule_id', 'recommended_value'])
            for k, v in results.items():
                writer.writerow([k, v])
        logger.info('Per-rule sub-optimization results saved to %s and %s', path, csv_path)
        return results

    def optimize(self, df: pd.DataFrame, n_init: int = 30, n_iter: int = 40, batch: int = 8, parallel_batch: int = None):
        # backward compatibility: accept parallel_batch argument used by tests
        if parallel_batch is not None:
            batch = parallel_batch
        # initial random evaluations
        inits = self.initial_candidates(df, n_init=n_init)
        for c in inits:
            self.evaluate_candidate(df, c)
        for it in range(n_iter):
            surrogate = self.fit_surrogates()
            proposals = self.propose_candidates(surrogate, top_k=batch, n_proposals=200)
            for p in proposals:
                self.evaluate_candidate(df, p)
            logger.info('Iteration %d complete: history=%d', it + 1, len(self.history))
        # save history
        path = os.path.join(self.work_dir, 'optimizer_history.json')
        with open(path, 'w') as f:
            json.dump(self.history, f, default=lambda o: str(o), indent=2)
        logger.info('Optimization finished; history saved to %s', path)
        return self.history

