"""Headless runner for the full AML threshold optimization experiment.

Usage:
    python run_full_experiment.py --n_transactions 100000 --n_init 40 --n_iter 80 --work_dir results

The script will:
- Generate synthetic data
- Run baseline rule evaluation
- Run BayesianOptimizer with provided options
- Save optimizer history, best thresholds (JSON), per-rule CSVs
- Produce Plotly HTML report (pareto front, iteration progression)
- Attempt to export HTML -> PDF using wkhtmltopdf (optional)
"""
import argparse
import json
import os
import sys
from pathlib import Path

# When running the script as `python scripts/run_full_experiment.py` the
# working directory for imports is the `scripts/` folder, which means the
# project root is not on sys.path by default. Ensure the repo root is added
# so `import aml_opt.*` works without the user setting PYTHONPATH.
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pandas as pd
import plotly.graph_objects as go

from aml_opt.data_generator import DataGenerator
from aml_opt.sam_rules import SAMRulesEngine
from aml_opt.evaluator import RuleEvaluator
from aml_opt.optimizer import BayesianOptimizer


def make_report(history, best, out_dir: Path):
    """Build a single-file, self-contained HTML report and a short HTML brief.

    The single-file report embeds Plotly figures and optimizer summaries so it can be
    shared as a single artifact. A condensed brief (brief.html) is also written and
    converted to PDF if wkhtmltopdf is available on the host.
    """
    from datetime import datetime

    out_dir.mkdir(parents=True, exist_ok=True)

    # Pareto
    pareto_fig = go.Figure()
    pareto_fig.add_trace(go.Scatter(
        x=[h['FPR'] for h in history],
        y=[h['TPR'] for h in history],
        mode='markers', name='Candidates',
        text=[f"iter:{i}" for i in range(len(history))]
    ))
    pareto_fig.update_layout(title='Pareto (TPR vs FPR)', xaxis_title='FPR', yaxis_title='TPR')

    # Iteration progression
    iter_fig = go.Figure()
    iter_fig.add_trace(go.Scatter(x=[i for i in range(len(history))], y=[h['TPR'] for h in history], mode='lines+markers', name='TPR'))
    iter_fig.add_trace(go.Scatter(x=[i for i in range(len(history))], y=[h['FPR'] for h in history], mode='lines+markers', name='FPR'))
    iter_fig.update_layout(title='Iteration progression', xaxis_title='Iteration', yaxis_title='Metric')

    # Save standalone figure files (for compatibility / quick view)
    pareto_path = out_dir / 'pareto.html'
    iter_path = out_dir / 'iteration_progression.html'
    pareto_fig.write_html(str(pareto_path))
    iter_fig.write_html(str(iter_path))

    # Save JSON artifacts
    with open(out_dir / 'best_thresholds.json', 'w') as f:
        json.dump(best['candidate'], f, indent=2)
    with open(out_dir / 'optimizer_history.json', 'w') as f:
        json.dump(history, f, default=str, indent=2)

    # Prepare inline HTML fragments for a single-file report
    # Include plotlyjs once (include in the first figure HTML output)
    pareto_html_fragment = pareto_fig.to_html(full_html=False, include_plotlyjs='include')
    iter_html_fragment = iter_fig.to_html(full_html=False, include_plotlyjs=False)

    # Summary tables and key stats
    best_metrics = {k: best.get(k) for k in ('TPR', 'FPR', 'alerts')}
    top_candidates = sorted(history, key=lambda h: (h['TPR'] - h['FPR']), reverse=True)[:10]

    top_rows = """
    <table class='table'><thead><tr><th>#</th><th>TPR</th><th>FPR</th><th>Score</th></tr></thead><tbody>
    """
    for i, c in enumerate(top_candidates, 1):
        score = c['TPR'] - c['FPR']
        top_rows += f"<tr><td>{i}</td><td>{c['TPR']:.4f}</td><td>{c['FPR']:.4f}</td><td>{score:.4f}</td></tr>"
    top_rows += "</tbody></table>"

    # Single-file polished HTML
    timestamp = datetime.utcnow().isoformat() + 'Z'
    css = """
    <style>
    body{font-family: Arial, Helvetica, sans-serif; margin: 24px}
    h1{color:#003366}
    .summary{margin-bottom:18px}
    .table{border-collapse: collapse; width: 60%;}
    .table th, .table td{border:1px solid #ddd;padding:8px;text-align:center}
    .meta{color:#555;font-size:0.9em}
    </style>
    """

    report_html = f"""<!doctype html>
    <html>
    <head>
      <meta charset='utf-8'/>
      <title>AML Optimization Report</title>
      {css}
    </head>
    <body>
      <h1>AML Optimization Report</h1>
      <div class='meta'>Generated: {timestamp} | iterations: {len(history)}</div>
      <div class='summary'>
        <h2>Best candidate</h2>
        <pre>{json.dumps(best['candidate'], indent=2)}</pre>
        <p><strong>Metrics:</strong> TPR={best_metrics.get('TPR'):.4f} | FPR={best_metrics.get('FPR'):.4f} | alerts={best_metrics.get('alerts')}</p>
      </div>
      <h2>Pareto (embedded)</h2>
      {pareto_html_fragment}
      <h2>Iteration progression</h2>
      {iter_html_fragment}
      <h2>Top candidates (by TPR-FPR)</h2>
      {top_rows}
      <hr/>
      <p class='meta'>Artifacts: <code>best_thresholds.json</code>, <code>optimizer_history.json</code></p>
    </body>
    </html>
    """

    single_report_path = out_dir / 'report_single.html'
    with open(single_report_path, 'w', encoding='utf-8') as f:
        f.write(report_html)

    # Create a short HTML brief (concise, to be converted to PDF)
    brief_html = f"""<!doctype html>
    <html><head><meta charset='utf-8'/><title>AML Optimization Brief</title>{css}</head><body>
    <h1>AML Optimization — Brief</h1>
    <div class='meta'>Generated: {timestamp}</div>
    <h2>Top result</h2>
    <pre>{json.dumps(best['candidate'], indent=2)}</pre>
    <p><strong>Metrics:</strong> TPR={best_metrics.get('TPR'):.4f} | FPR={best_metrics.get('FPR'):.4f} | alerts={best_metrics.get('alerts')}</p>
    <h3>Notes for investigators</h3>
    <ul>
      <li>Recommended threshold set above saves in <code>best_thresholds.json</code>.</li>
      <li>Expected investigator workload ~ <strong>{best_metrics.get('alerts')}</strong> alerts/day.</li>
      <li>Consider tuning rules with highest false positive rates first (see full report).</li>
    </ul>
    </body></html>"""
    brief_path = out_dir / 'brief.html'
    with open(brief_path, 'w', encoding='utf-8') as f:
        f.write(brief_html)

    return single_report_path, brief_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_transactions', type=int, default=100000)
    parser.add_argument('--n_customers', type=int, default=20000)
    parser.add_argument('--n_init', type=int, default=40)
    parser.add_argument('--n_iter', type=int, default=80)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--work_dir', type=str, default='results', help='Output directory (relative to current working directory)')
    parser.add_argument('--wkhtmltopdf-path', type=str, default=None, help='Optional path to wkhtmltopdf binary (overrides system PATH)')
    args = parser.parse_args()

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Generating transactions...')
    gen = DataGenerator(n_transactions=args.n_transactions, n_customers=args.n_customers, seed=42)
    df = gen.generate_transactions()
    df = gen.inject_patterns(df, intensity=0.05)

    print('Evaluating baseline rules...')
    engine = SAMRulesEngine()
    masks = engine.evaluate(df)
    evalr = RuleEvaluator(max_alerts_per_day=1000, min_precision_per_rule=0.1, investigators=5)
    per_rule = evalr.evaluate_per_rule(masks, df)
    agg = evalr.evaluate_aggregated(masks, df)
    per_rule.to_csv(out_dir / 'per_rule_baseline.csv')

    print('Running optimizer... (this may take a while)')
    opt = BayesianOptimizer(engine, evalr, work_dir=str(out_dir))
    history = opt.optimize(df, n_init=args.n_init, n_iter=args.n_iter, batch=args.batch)

    print('Saving and building report...')
    best = max(history, key=lambda h: h['TPR'] - h['FPR'])
    single_report_path, brief_path = make_report(history, best, out_dir)
    print('Single-file report generated at', single_report_path)
    print('Brief (HTML) generated at', brief_path)

    # Per-rule comparison and automated remediation
    try:
        from aml_opt.reports import generate_recommendations
        from aml_opt.remediation import apply_recommendations_to_engine
        # Evaluate best thresholds per-rule
        engine.thresholds = best['candidate']
        masks_opt = engine.evaluate(df)
        per_opt = evalr.evaluate_per_rule(masks_opt, df)
        per_opt.to_csv(out_dir / 'per_rule_optimized.csv')
        # generate recommendations
        rec_df = generate_recommendations(per_rule.reset_index(), per_opt.reset_index(), str(out_dir))
        recommended = apply_recommendations_to_engine(engine, rec_df, str(out_dir))
        print('Per-rule recommendations saved to', out_dir / 'per_rule_recommendations.csv')
        print('Recommended thresholds saved to', out_dir / 'recommended_thresholds.json')

        # If any rules violate precision, run per-rule sub-optimization to try to recover precision
        try:
            per = evalr.evaluate_per_rule(masks, df)
            low_precision_rules = list(per[per['precision'] < evalr.min_precision_per_rule].index)
            if len(low_precision_rules) > 0:
                per_rule_constraints = {rid: {'min_precision': evalr.min_precision_per_rule, 'min_recall': 0.0} for rid in low_precision_rules}
                print('Detected low-precision rules, running per-rule sub-optimization for:', low_precision_rules)
                sub_results = opt.enforce_per_rule_constraints(df, per_rule_constraints, n_iter=8, n_samples=200)
                print('Per-rule sub-optimization results saved to', out_dir / 'per_rule_subopt.json')
        except Exception as e2:
            print('Per-rule sub-optimization step failed:', e2)
    except Exception as e:
        print('Automated per-rule recommendation step failed:', e)

    # Attempt PDF conversion of the brief if wkhtmltopdf available
    try:
        import subprocess
        wk_cmd = args.wkhtmltopdf_path if args.wkhtmltopdf_path else 'wkhtmltopdf'
        brief_pdf_path = out_dir / 'brief.pdf'
        subprocess.run([wk_cmd, str(brief_path), str(brief_pdf_path)], check=True)
        print('PDF brief generated at', brief_pdf_path)
    except Exception as e:
        print('wkhtmltopdf not available or failed:', e)
        print('Attempting headless Chrome/Edge as a fallback...')
        # Try common Chrome/Edge locations / PATH
        import shutil
        chrome_candidates = [
            shutil.which('chrome'),
            shutil.which('chrome.exe'),
            shutil.which('msedge'),
            shutil.which('msedge.exe'),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ]
        chrome_path = next((p for p in chrome_candidates if p), None)
        if chrome_path:
            try:
                brief_pdf_path = out_dir / 'brief.pdf'
                pdf_arg = f"--print-to-pdf={str(brief_pdf_path)}"
                subprocess.run([chrome_path, '--headless', '--disable-gpu', pdf_arg, 'file://' + str(brief_path)], check=True)
                print('PDF brief generated via headless browser at', brief_pdf_path)
            except Exception as e2:
                print('Headless browser PDF conversion failed:', e2)
                print('To generate the PDF brief, install wkhtmltopdf (https://wkhtmltopdf.org/) or ensure Chrome/Edge is available in PATH.')
        else:
            print('No headless browser found. To generate the PDF brief, install wkhtmltopdf (https://wkhtmltopdf.org/) or Chrome/Edge and make it available on PATH.')

    print('Full run complete. Artifacts saved to', out_dir)
