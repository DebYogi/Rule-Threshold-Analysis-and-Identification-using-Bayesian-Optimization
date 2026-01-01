"""Visualization helpers using Plotly for Pareto, ROC/PR, heatmaps, sensitivity analysis."""
import logging
import plotly.graph_objects as go
import pandas as pd

logger = logging.getLogger('aml_opt.visualization')


class VisualizationDashboard:
    def __init__(self):
        pass

    def pareto_front(self, history):
        df = pd.DataFrame([{'TPR': h['TPR'], 'FPR': h['FPR']} for h in history])
        df['idx'] = df.index
        # mark Pareto-optimal points
        pareto_mask = []
        for i in range(len(df)):
            better = (df['TPR'] >= df.loc[i,'TPR']) & (df['FPR'] <= df.loc[i,'FPR'])
            pareto_mask.append(not ((better) & ((df['TPR'] > df.loc[i,'TPR']) | (df['FPR'] < df.loc[i,'FPR']))).any())
        df['pareto'] = pareto_mask
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.loc[~df['pareto'],'FPR'], y=df.loc[~df['pareto'],'TPR'], mode='markers', name='Candidates'))
        fig.add_trace(go.Scatter(x=df.loc[df['pareto'],'FPR'], y=df.loc[df['pareto'],'TPR'], mode='markers+text', text=df.loc[df['pareto'],'idx'], name='Pareto Front', marker=dict(size=10, color='red')))
        fig.update_layout(title='Pareto front (TPR vs FPR)', xaxis_title='FPR', yaxis_title='TPR')
        return fig

    def roc_bar(self, per_rule_metrics):
        fig = go.Figure()
        for rid, m in per_rule_metrics.items():
            auc_val = m.get('roc_auc')
            if auc_val is None:
                auc_val = 0.0
            fig.add_trace(go.Bar(name=rid, x=[rid], y=[auc_val]))
        fig.update_layout(title='Per Rule ROC AUC', xaxis_title='Rule', yaxis_title='ROC AUC')
        return fig

    def pr_bar(self, per_rule_metrics):
        fig = go.Figure()
        for rid, m in per_rule_metrics.items():
            pr_val = m.get('pr_auc')
            if pr_val is None:
                pr_val = 0.0
            fig.add_trace(go.Bar(name=rid, x=[rid], y=[pr_val]))
        fig.update_layout(title='Per Rule PR AUC', xaxis_title='Rule', yaxis_title='PR AUC')
        return fig

    def alerts_distribution(self, alerts_df):
        if alerts_df is None or len(alerts_df) == 0:
            return None
        df = alerts_df.copy()
        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        series = df.groupby('date').size()
        fig = go.Figure(data=go.Bar(x=series.index, y=series.values))
        fig.update_layout(title='Daily Alert Volume', xaxis_title='Date', yaxis_title='Alerts')
        return fig

    def rule_interaction_heatmap(self, masks):
        # masks: dict rule_id -> boolean array
        import numpy as np
        keys = sorted(masks.keys())
        n = len(keys)
        mat = np.zeros((n,n), dtype=float)
        for i, ki in enumerate(keys):
            for j, kj in enumerate(keys):
                a = masks[ki].astype(int)
                b = masks[kj].astype(int)
                mat[i,j] = ((a & b).sum()) / (a.sum() + 1e-9)
        fig = go.Figure(data=go.Heatmap(z=mat, x=keys, y=keys, colorscale='Viridis'))
        fig.update_layout(title='Rule Interaction Heatmap')
        return fig

    def sensitivity_heatmap(self, history, param_name):
        # compute sensitivity of objective to a parameter robustly for discrete or continuous params
        import numpy as np
        rows = []
        for h in history:
            cand = h.get('candidate', {})
            val = cand.get(param_name)
            # skip missing params
            if val is None:
                continue
            rows.append({'param': val, 'score': h.get('TPR', 0.0) - h.get('FPR', 0.0)})
        df = pd.DataFrame(rows)
        if df.empty:
            logger.info(f'No data for sensitivity of {param_name}')
            return None
        # If parameter is discrete with few unique values, plot mean score per value
        uniq = df['param'].nunique()
        if uniq <= 10:
            agg = df.groupby('param')['score'].agg(['mean','count']).reset_index().sort_values('param')
            fig = go.Figure(data=go.Bar(x=agg['param'].astype(str), y=agg['mean'], text=agg['count'], textposition='auto'))
            fig.update_layout(title=f'Sensitivity of {param_name} (discrete)', xaxis_title=param_name, yaxis_title='Mean (TPR-FPR)')
            return fig
        # Otherwise bin into quantile buckets but guard against duplicates
        try:
            df['bin'] = pd.qcut(df['param'], q=10, duplicates='drop')
            agg = df.groupby('bin')['score'].mean().reset_index()
            fig = go.Figure(data=go.Bar(x=agg['bin'].astype(str), y=agg['score']))
            fig.update_layout(title=f'Sensitivity of {param_name}', xaxis_title=param_name, yaxis_title='Mean (TPR-FPR)')
            return fig
        except Exception as e:
            # fallback: group by rounded value
            df['param_round'] = df['param'].apply(lambda x: round(float(x), 2))
            agg = df.groupby('param_round')['score'].mean().reset_index().sort_values('param_round')
            fig = go.Figure(data=go.Bar(x=agg['param_round'].astype(str), y=agg['score']))
            fig.update_layout(title=f'Sensitivity of {param_name} (rounded)', xaxis_title=param_name, yaxis_title='Mean (TPR-FPR)')
            return fig
