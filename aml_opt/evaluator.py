"""RuleEvaluator: compute metrics, constraint checks, and reporting helpers."""
import logging
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc

logger = logging.getLogger('aml_opt.evaluator')


class RuleEvaluator:
    def __init__(self, max_alerts_per_day: int = 1000, min_precision_per_rule: float = 0.1, investigators: int = 5):
        self.max_alerts_per_day = max_alerts_per_day
        self.min_precision_per_rule = min_precision_per_rule
        self.investigators = max(1, investigators)

    def _confusion(self, y_true, y_pred):
        TP = int(((y_pred == 1) & (y_true == 1)).sum())
        FP = int(((y_pred == 1) & (y_true == 0)).sum())
        FN = int(((y_pred == 0) & (y_true == 1)).sum())
        TN = int(((y_pred == 0) & (y_true == 0)).sum())
        return TP, FP, TN, FN

    def evaluate_per_rule(self, masks: Dict[str, np.ndarray], df: pd.DataFrame) -> pd.DataFrame:
        y_true = df['label'].values.astype(int)
        results = []
        try:
            tmin = pd.to_datetime(df['timestamp']).min()
            tmax = pd.to_datetime(df['timestamp']).max()
            days = max(1, (tmax - tmin).days)
        except Exception:
            days = 1
        for rid, mask in masks.items():
            y_pred = mask.astype(int)
            TP, FP, TN, FN = self._confusion(y_true, y_pred)
            TPR = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TPR
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            alerts_count = int(y_pred.sum())
            alerts_per_day = alerts_count / days
            workload_per_investigator = alerts_per_day / self.investigators
            try:
                fpr, tpr, _ = roc_curve(y_true, y_pred)
                roc_auc = auc(fpr, tpr)
            except Exception:
                roc_auc = None
                fpr = tpr = None
            try:
                prec, rec, _ = precision_recall_curve(y_true, y_pred)
                pr_auc = auc(rec, prec)
            except Exception:
                pr_auc = None
                prec = rec = None
            results.append({
                'rule_id': rid,
                'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN,
                'TPR': TPR, 'FPR': FPR, 'precision': precision, 'recall': recall, 'f1': f1,
                'alerts_count': alerts_count, 'alerts_per_day': alerts_per_day,
                'workload_per_investigator': workload_per_investigator,
                'roc_auc': roc_auc, 'pr_auc': pr_auc
            })
        pdf = pd.DataFrame(results).set_index('rule_id')
        return pdf

    def evaluate_aggregated(self, masks: Dict[str, np.ndarray], df: pd.DataFrame) -> Dict[str, Any]:
        if len(masks) == 0:
            raise ValueError('No masks provided')
        combined = np.zeros(len(next(iter(masks.values()))), dtype=bool)
        for m in masks.values():
            combined = combined | m
        y_true = df['label'].values.astype(int)
        y_pred = combined.astype(int)
        TP, FP, TN, FN = self._confusion(y_true, y_pred)
        TPR = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        try:
            tmin = pd.to_datetime(df['timestamp']).min()
            tmax = pd.to_datetime(df['timestamp']).max()
            days = max(1, (tmax - tmin).days)
        except Exception:
            days = 1
        alerts_count = int(y_pred.sum())
        alerts_per_day = alerts_count / days
        constraints_ok = True
        violations = []
        if alerts_per_day > self.max_alerts_per_day:
            constraints_ok = False
            violations.append('alert_volume_exceeds')
        per_rule = self.evaluate_per_rule(masks, df)
        low_precision_rules = list(per_rule[per_rule['precision'] < self.min_precision_per_rule].index)
        if len(low_precision_rules) > 0:
            constraints_ok = False
            violations.append({'low_precision_rules': low_precision_rules})
        workload = alerts_per_day / self.investigators
        return {
            'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN, 'TPR': TPR, 'FPR': FPR, 'precision': precision,
            'alerts_count': alerts_count, 'alerts_per_day': alerts_per_day, 'workload_per_investigator': workload,
            'constraints_ok': constraints_ok, 'violations': violations, 'per_rule': per_rule
        }
