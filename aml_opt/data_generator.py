"""DataGenerator for synthetic AML transaction dataset and alert generation."""
import logging
from datetime import datetime, timedelta
from typing import Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger('aml_opt.data_generator')


class DataGenerator:
    def __init__(self, n_transactions: int = 100_000, n_customers: int = 10_000, seed: int = 42):
        self.n = n_transactions
        self.n_customers = min(n_customers, n_transactions)
        self.seed = seed
        np.random.seed(seed)

    def generate_transactions(self) -> pd.DataFrame:
        logger.info('Generating %d transactions for %d customers', self.n, self.n_customers)
        customer_ids = np.random.choice(np.arange(self.n_customers), size=self.n, replace=True)
        amounts = np.random.lognormal(mean=3.5, sigma=1.2, size=self.n) * 20
        country_risk_score = np.clip(np.random.beta(1.2, 8.0, size=self.n), 0, 1)
        customer_risk_score = np.clip(np.random.beta(1.0, 3.0, size=self.n), 0, 1)
        transaction_types = np.random.choice(['payment', 'transfer', 'cash_withdrawal', 'deposit'],
                                             size=self.n, p=[0.5, 0.25, 0.15, 0.1])
        start = datetime.now() - timedelta(days=30)
        timestamps = [start + timedelta(seconds=int(x)) for x in np.random.uniform(0, 30 * 24 * 3600, size=self.n)]
        time_of_day = np.array([ts.hour for ts in timestamps])

        df = pd.DataFrame({
            'transaction_id': np.arange(self.n),
            'customer_id': customer_ids,
            'amount': amounts,
            'country_risk_score': country_risk_score,
            'customer_risk_score': customer_risk_score,
            'transaction_type': transaction_types,
            'timestamp': timestamps,
            'time_of_day': time_of_day,
        })
        df['counterparty_id'] = np.random.randint(0, int(self.n_customers * 1.2), size=self.n)
        df['is_pep'] = (np.random.rand(self.n) < 0.01).astype(int)
        df['adverse_media'] = (np.random.rand(self.n) < 0.005).astype(int)

        # generate explainable aml_score based on patterns
        df['aml_score'] = (
            0.35 * (df['amount'] > 10000).astype(float)
            + 0.2 * (df['country_risk_score'] > 0.7).astype(float)
            + 0.2 * df['customer_risk_score']
            + 0.15 * df['is_pep']
            + 0.1 * df['adverse_media']
        )
        df['aml_score'] += np.random.normal(0, 0.05, size=self.n)
        df['aml_score'] = np.clip(df['aml_score'], 0, 1)
        df['label'] = (df['aml_score'] > 0.55).astype(int)
        self.transactions = df
        return df

    def inject_patterns(self, df: pd.DataFrame, intensity: float = 0.05) -> pd.DataFrame:
        df = df.copy()
        n_bad_customers = max(1, int(self.n_customers * intensity))
        bad_customers = np.random.choice(np.arange(self.n_customers), size=n_bad_customers, replace=False)
        logger.info('Injecting patterns into %d customers', n_bad_customers)
        for c in bad_customers:
            mask = df['customer_id'] == c
            if mask.sum() == 0:
                continue
            idx = df[mask].index
            upsample = np.random.choice(idx, size=max(1, int(len(idx) * 0.2)), replace=False)
            df.loc[upsample, 'amount'] *= np.random.uniform(10, 50)
            df.loc[mask, 'country_risk_score'] = np.clip(df.loc[mask, 'country_risk_score'] + np.random.uniform(0.3, 0.6), 0, 1)
            df.loc[mask, 'customer_risk_score'] = np.clip(df.loc[mask, 'customer_risk_score'] + np.random.uniform(0.2, 0.7), 0, 1)
            if np.random.rand() < 0.2:
                df.loc[mask, 'is_pep'] = 1
        df['aml_score'] = (
            0.35 * (df['amount'] > 10000).astype(float)
            + 0.2 * (df['country_risk_score'] > 0.7).astype(float)
            + 0.2 * df['customer_risk_score']
            + 0.15 * df['is_pep']
            + 0.1 * df['adverse_media']
        )
        df['aml_score'] += np.random.normal(0, 0.05, size=len(df))
        df['aml_score'] = np.clip(df['aml_score'], 0, 1)
        df['label'] = (df['aml_score'] > 0.55).astype(int)
        self.transactions = df
        return df

    def create_alerts(self, df, masks) -> pd.DataFrame:
        alerts = []
        ts = df['timestamp'].values
        custs = df['customer_id'].values
        for rule_id, mask in masks.items():
            idxs = np.where(mask)[0]
            for i in idxs:
                alerts.append({'timestamp': ts[i], 'customer_id': int(custs[i]), 'rule_id': rule_id})
        alerts_df = pd.DataFrame(alerts)
        self.alerts = alerts_df
        return alerts_df
