"""SAM-like rule implementations (10 rules). Rules are vectorized and expose thresholds and ranges."""
from typing import Dict, Any
import logging
import numpy as np
import pandas as pd

from .gpu_helper import gpu_helper

logger = logging.getLogger('aml_opt.sam_rules')


class SAMRulesEngine:
    def __init__(self, thresholds: Dict[str, Any] = None, enable_rules=None):
        self.thresholds = thresholds or self.default_thresholds()
        self.enable = set(enable_rules) if enable_rules is not None else set(range(1, 11))

    @staticmethod
    def default_thresholds():
        return {
            'rule1_amount': {'default': 50000.0, 'range': (10000.0, 200000.0)},
            'rule2_count': {'default': 5, 'range': (2, 20)},
            'rule2_hours': {'default': 6, 'range': (1, 24)},
            'rule3_risk_delta': {'default': 0.4, 'range': (0.05, 1.0)},
            'rule4_hour_start': {'default': 0, 'range': (0, 23)},
            'rule4_hour_end': {'default': 5, 'range': (0, 23)},
            'rule4_freq': {'default': 3, 'range': (1, 20)},
            'rule5_report_threshold': {'default': 10000.0, 'range': (5000.0, 25000.0)},
            'rule5_freq': {'default': 3, 'range': (1, 20)},
            'rule6_country_risk': {'default': 0.7, 'range': (0.3, 0.99)},
            'rule7_new_counterparties': {'default': 5, 'range': (1, 50)},
            'rule7_days': {'default': 30, 'range': (1, 180)},
            'rule8_velocity': {'default': 5000.0, 'range': (1000.0, 20000.0)},
            'rule10_network_size': {'default': 10, 'range': (3, 200)},
            'rule10_clustering': {'default': 0.2, 'range': (0.0, 1.0)},
        }

    def _get(self, key):
        # return explicit threshold if set, otherwise fall back to default threshold definitions
        v = self.thresholds.get(key)
        if isinstance(v, dict) and 'default' in v:
            return v['default']
        if v is not None:
            return v
        # fallback to default thresholds
        defaults = self.default_thresholds()
        if key in defaults:
            return defaults[key]['default']
        return None

    def evaluate(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        n = len(df)
        masks = {}
        # GPU quick path for simple rules
        if gpu_helper.use_cupy:
            try:
                cp = gpu_helper.cp
                amounts = cp.asarray(df['amount'].values)
                cr = cp.asarray(df['country_risk_score'].values)
                is_pep = cp.asarray(df.get('is_pep', np.zeros(n)).values)
                adverse = cp.asarray(df.get('adverse_media', np.zeros(n)).values)
                # R1
                if 1 in self.enable:
                    th = float(self._get('rule1_amount'))
                    masks['R1'] = cp.asnumpy(amounts > th).astype(bool)
                else:
                    masks['R1'] = np.zeros(n, dtype=bool)
                # R6
                if 6 in self.enable:
                    th6 = float(self._get('rule6_country_risk'))
                    masks['R6'] = cp.asnumpy(cr > th6).astype(bool)
                else:
                    masks['R6'] = np.zeros(n, dtype=bool)
                # R9
                if 9 in self.enable:
                    masks['R9'] = cp.asnumpy((is_pep == 1) | (adverse == 1)).astype(bool)
                else:
                    masks['R9'] = np.zeros(n, dtype=bool)
            except Exception as e:
                logger.warning('GPU quick path failed: %s; falling back to CPU', e)
                masks = {}

        # CPU rules / remaining rules
        # Rule 1,6,9 may already be set
        if 'R1' not in masks:
            masks['R1'] = (df['amount'].values > float(self._get('rule1_amount'))) if 1 in self.enable else np.zeros(n, dtype=bool)
        # Rule 2
        if 2 in self.enable:
            masks['R2'] = self._rule2(df)
        else:
            masks['R2'] = np.zeros(n, dtype=bool)
        # Rule 3
        if 3 in self.enable:
            masks['R3'] = self._rule3(df)
        else:
            masks['R3'] = np.zeros(n, dtype=bool)
        # Rule 4
        if 4 in self.enable:
            masks['R4'] = self._rule4(df)
        else:
            masks['R4'] = np.zeros(n, dtype=bool)
        # Rule 5
        if 5 in self.enable:
            masks['R5'] = self._rule5(df)
        else:
            masks['R5'] = np.zeros(n, dtype=bool)
        # Rule 6 fallback
        if 'R6' not in masks:
            masks['R6'] = (df['country_risk_score'].values > float(self._get('rule6_country_risk'))) if 6 in self.enable else np.zeros(n, dtype=bool)
        # Rule 7
        if 7 in self.enable:
            masks['R7'] = self._rule7(df)
        else:
            masks['R7'] = np.zeros(n, dtype=bool)
        # Rule 8
        if 8 in self.enable:
            masks['R8'] = self._rule8(df)
        else:
            masks['R8'] = np.zeros(n, dtype=bool)
        # Rule 9 fallback
        if 'R9' not in masks:
            masks['R9'] = ((df.get('is_pep', 0) == 1) | (df.get('adverse_media', 0) == 1)).values if 9 in self.enable else np.zeros(n, dtype=bool)
        # Rule 10
        if 10 in self.enable:
            masks['R10'] = self._rule10(df)
        else:
            masks['R10'] = np.zeros(n, dtype=bool)

        for k in list(masks.keys()):
            masks[k] = np.asarray(masks[k], dtype=bool)
        return masks

    def _rule2(self, df):
        N = int(self._get('rule2_count'))
        T_hours = float(self._get('rule2_hours'))
        T_seconds = T_hours * 3600
        mask = np.zeros(len(df), dtype=bool)
        grouped = df[['customer_id', 'timestamp']].sort_values('timestamp').groupby('customer_id')
        for cid, g in grouped:
            ts = pd.to_datetime(g['timestamp']).astype('int64') // 1_000_000_000
            idx = g.index.values
            if len(ts) <= 1:
                continue
            left = np.searchsorted(ts, ts - T_seconds, side='left')
            right = np.searchsorted(ts, ts + T_seconds, side='right')
            counts = right - left
            mask[idx] = counts > N
        return mask

    def _rule3(self, df):
        delta = float(self._get('rule3_risk_delta'))
        mask = np.zeros(len(df), dtype=bool)
        grouped = df[['customer_id', 'country_risk_score']].groupby('customer_id')
        for cid, g in grouped:
            arr = g['country_risk_score'].values
            idx = g.index.values
            if len(arr) <= 1:
                continue
            diffs = np.abs(np.diff(arr, prepend=arr[0]))
            mask[idx] = diffs > delta
        return mask

    def _rule4(self, df):
        hs = int(self._get('rule4_hour_start'))
        he = int(self._get('rule4_hour_end'))
        freq = int(self._get('rule4_freq'))
        if he < hs:
            time_mask = lambda h: (h >= hs) | (h <= he)
        else:
            time_mask = lambda h: (h >= hs) & (h <= he)
        un = time_mask(df['time_of_day'].values)
        mask = np.zeros(len(df), dtype=bool)
        grouped = df.copy()
        grouped['is_unusual_hour'] = un
        for cid, g in grouped.groupby('customer_id'):
            if g['is_unusual_hour'].sum() >= freq:
                mask[g.index] = g['is_unusual_hour']
        return mask

    def _rule5(self, df):
        report_th = float(self._get('rule5_report_threshold'))
        freq = int(self._get('rule5_freq'))
        lower = report_th * 0.85
        upper = report_th - 1e-6
        mask = np.zeros(len(df), dtype=bool)
        df['is_structuring_amount'] = ((df['amount'] >= lower) & (df['amount'] <= upper))
        for cid, g in df.set_index('timestamp').groupby('customer_id'):
            if g['is_structuring_amount'].sum() >= freq:
                mask[g.index] = g['is_structuring_amount']
        df.drop(columns=['is_structuring_amount'], inplace=True)
        return mask

    def _rule7(self, df):
        N = int(self._get('rule7_new_counterparties'))
        days = int(self._get('rule7_days'))
        T_seconds = days * 24 * 3600
        mask = np.zeros(len(df), dtype=bool)
        grouped = df[['customer_id', 'counterparty_id', 'timestamp']].sort_values('timestamp').groupby('customer_id')
        for cid, g in grouped:
            ts = (pd.to_datetime(g['timestamp']).astype('int64') // 1_000_000_000).values
            cparts = g['counterparty_id'].values
            idx = g.index.values
            for i in range(len(ts)):
                left = np.searchsorted(ts, ts[i] - T_seconds, side='left')
                uniq = np.unique(cparts[left:i+1]).size
                if uniq > N:
                    mask[idx[i]] = True
        return mask

    def _rule8(self, df):
        vel_th = float(self._get('rule8_velocity'))
        mask = np.zeros(len(df), dtype=bool)
        grouped = df[['customer_id', 'amount', 'timestamp']].sort_values('timestamp').groupby('customer_id')
        for cid, g in grouped:
            arr_t = (pd.to_datetime(g['timestamp']).astype('int64') // 1_000_000_000).values
            arr_amt = g['amount'].values
            idx = g.index.values
            if len(arr_t) <= 1:
                continue
            inter = np.diff(arr_t, prepend=arr_t[0])
            inter = np.maximum(inter, 1)
            vel = arr_amt / inter
            mask[idx] = vel > vel_th
        return mask

    def _rule10(self, df):
        N = int(self._get('rule10_network_size'))
        cc_th = float(self._get('rule10_clustering'))
        mask = np.zeros(len(df), dtype=bool)
        grouped = df[['customer_id', 'counterparty_id', 'timestamp']].groupby('customer_id')
        for cid, g in grouped:
            idx = g.index.values
            uniq_cps = np.unique(g['counterparty_id'].values)
            net_size = uniq_cps.size
            if net_size <= N:
                continue
            cp_groups = {}
            for cp_id, row in g.groupby('counterparty_id'):
                cp_groups[cp_id] = set(row.index.values)
            total_pairs = 0
            connected_pairs = 0
            cps = list(cp_groups.keys())
            for i in range(len(cps)):
                for j in range(i+1, len(cps)):
                    total_pairs += 1
                    if len(cp_groups[cps[i]].intersection(cp_groups[cps[j]])) > 0:
                        connected_pairs += 1
            clustering = (connected_pairs / total_pairs) if total_pairs > 0 else 0.0
            if clustering < cc_th:
                mask[idx] = True
        return mask
