# AML Threshold Optimization (SAM-like)

<span style="color:red">IMPORTANT: This README provides step-by-step instructions to run the notebook-based AML threshold optimization pipeline. Follow the sections below to reproduce the results and to run full-scale tuning.</span>

## Business objectives ✅

This repository is designed to help compliance and risk teams make data-driven decisions about AML rule thresholds. Key business objectives:

- **Reduce missed illicit activity** (increase detection rate / TPR) while minimizing the number of false alerts.
- **Keep investigator workload within capacity** (target alerts/day and investigators constraints).
- **Provide auditable, reproducible recommended thresholds** (JSON/CSV artifacts and optimizer history for forensics and sign-off).
- **Enable rapid what-if analysis** so policy teams can evaluate trade-offs between detection and operational burden.
- **Produce actionable investigator guidance** (concise brief + dashboard) for prompt triage and tuning.

Metrics mapping (how business goals map to metrics):
- **TPR (Recall)** → goal: higher means fewer missed AML transactions.
- **FPR** → drives alert volume and investigator workload (alerts/day ≈ FPR * transactions/day).
- **Precision** → efficiency: fraction of alerts that are true positives (higher is better for operational efficiency).


## How to use this project — High-level steps (What to do) ▶️

1. **Prepare environment**: create a Python environment, install requirements (see Quickstart below).
2. **Generate or ingest data**: run the `DataGenerator` for synthetic experiments, or feed a sanitized historical dataset.
3. **Evaluate baseline**: run `SAMRulesEngine` against baseline thresholds and capture per-rule metrics.
4. **Run a short optimization demo** (small n_init/n_iter) to sanity-check configuration and constraints.
5. **Run full optimization** (e.g., 100k transactions, n_init=40, n_iter=80) to produce full optimizer history and final recommendations.
6. **Inspect results & choose candidate** using Pareto and decision guidance (see "How to interpret results").
7. **Apply recommended thresholds in a controlled test/A-B environment** and monitor real alert counts and precision before rolling to production.

> Tip: start small (1000s of transactions, 2–10 iterations) to validate configuration and constraints, then scale up.


## What is happening under the hood (What happens) 🔧

- The **DataGenerator** creates realistic transactions and injects AML patterns (synthetic ground truth) for controlled experiments.
- The **SAMRulesEngine** implements configurable SAM-like rules (R1–R10) and evaluates them vectorized on CPU/GPU.
- The **RuleEvaluator** computes per-rule and aggregated metrics (TP, FP, TPR, FPR, precision, alerts/day) and enforces operational constraints (max alerts, minimum precision per rule, investigators capacity).
- The **BayesianOptimizer** proposes candidate threshold sets, fits a surrogate model, and iteratively searches for Pareto-optimal trade-offs between TPR and FPR. If BoTorch/GPyTorch are not available, a sklearn Gaussian Process fallback is used.
- Visualizations (Plotly) and reports are produced for investigators and risk owners: Pareto front, iteration progression, per-rule ROC/PR, and a short PDF brief for investigators.


## How to interpret results — Practical guidance (How to interpret results) 📊

1. **Start with the Pareto front (TPR vs FPR)**
   - Each point is a candidate threshold set. Points on the Pareto front are non-dominated trade-offs (no other candidate has both higher TPR and lower FPR).
   - Choose a point that matches your operational constraint (e.g., alerts/day <= capacity) and then maximize TPR subject to that constraint.

2. **Translate FPR to operational load**
   - Use: **expected_alerts_per_day ≈ FPR * transactions_per_day**.
   - If you process 10k transactions/day and a candidate has FPR=0.05 → expected alerts/day ≈ 500.
   - Compare expected alerts/day to `investigators * avg_alerts_per_investigator_per_day` to assess feasibility.

3. **Look at precision and per-rule behavior**
   - If overall precision is low, identify which rules contribute most to false positives (use per-rule PR/ROC plots and the rule interaction heatmap).
   - Prioritize tuning high-FPR, low-precision rules or add upstream enrichment (e.g., scoring) before raising investigator workload.

4. **Check alerts and constraints**
   - Verify the chosen candidate respects `max_alerts_per_day` and `min_precision_per_rule` constraints from `config.yaml`.
   - The optimizer can be re-run with stricter constraints to produce only acceptable candidates.

5. **Operational decision examples**
   - If regulators demand high recall: accept higher alerts (move to candidate with higher TPR even if FPR increases), then use sampling of alerts for manual review and resource planning.
   - If investigators are overloaded: pick a stricter candidate with lower FPR (lower alerts) but keep an eye on the drop in TPR — evaluate business risk of missing cases.

6. **Use the brief + JSON outputs for sign-off & rollback**
   - Deliver `brief.pdf` and `best_thresholds.json` to stakeholders for sign-off.
   - Keep `optimizer_history.json` for auditability and to reproduce decisions.


## What this repository contains

- Synthetic data generator (100k transactions) — `aml_opt.data_generator.DataGenerator`
- 10 configurable SAM-like rules — `aml_opt.sam_rules.SAMRulesEngine`
- Rule evaluator with metrics and constraint enforcement — `aml_opt.evaluator.RuleEvaluator`
- Bayesian optimizer scaffold for multi-objective threshold tuning — `aml_opt.optimizer.BayesianOptimizer`
- GPU helper to use CuPy/PyTorch with CPU fallback — `aml_opt.gpu_helper.GPUHelper`
- Plotly visualization helpers and interactive dashboards — `aml_opt.visualization.VisualizationDashboard`
- Jupyter Notebook `aml_threshold_optimization.ipynb` that orchestrates data gen, optimization, and reporting
- Tests in `tests/` and CI workflow under `.github/workflows`

---

## Step-by-step Quickstart (Local)

1. Create and activate a Python environment (recommended):

   - Using conda:
     - conda create -n aml_opt python=3.9 -y
     - conda activate aml_opt

2. Install required packages:

   - pip install -r requirements.txt
   - Note: CuPy requires a matching CUDA toolchain; if not available, GPU acceleration will fall back to NumPy/PyTorch paths.

3. Run unit tests (sanity check):

   - pytest -q

4. Open the Jupyter Notebook:

   - jupyter lab  (or jupyter notebook)
   - Open `aml_threshold_optimization.ipynb` (or `notebooks/aml_threshold_optimization_rearranged.ipynb` for the reorganized demo)

5. Notebook execution guidance (recommended order):

   - Section: Environment & Dependencies — run to install/verify packages and GPU availability
   - Section: Imports & Config — set working directory and confirm seeds
   - Section: Data Generation — run `DataGenerator.generate_transactions()` then `inject_patterns()` for realism
   - Section: Rules Engine — instantiate `SAMRulesEngine` and evaluate baseline rules
   - Section: Evaluation — compute per-rule and aggregated metrics using `RuleEvaluator`
   - Section: Optimization — run `BayesianOptimizer.optimize()` (start with a small demo run first)
   - Section: Iteration Monitoring & Final Report — visualize iteration progression, Pareto front, and export final artifacts

6. Running a full production-like experiment:

   - Increase `DataGenerator(n_transactions=100000)` and ensure machine has sufficient memory and CPU/GPU resources
   - In the notebook, set optimizer configuration in `config.yaml` (e.g., `n_init`, `n_iter`, `parallel_batch`)
   - Monitor GPU memory using `aml_opt.gpu_helper.gpu_helper.memory_info()` and use smaller batch sizes if needed

---

## Output artifacts and where to find them

After running optimization (notebook or headless), the pipeline writes a set of artifacts to `results/` for auditing, sign-off, and remediation. Key files and their meaning:

- `results/best_thresholds.json` — the selected candidate thresholds (final recommendation) that you may sign-off and apply in a test environment.
- `results/optimizer_history.json` — full optimizer history (candidates, per-rule snapshots, aggregated metrics). Use this for replay and forensic analysis.
- `results/per_rule_baseline.csv` — per-rule metrics computed with the baseline thresholds before optimization.
- `results/per_rule_optimized.csv` — per-rule metrics after applying the chosen / best thresholds.
- `results/per_rule_comparison.csv` — a full comparison table (before vs after) including delta TPR/FPR and alerts counts.
- `results/per_rule_recommendations.csv` and `results/per_rule_recommendations.html` — prioritized remediation actions and a short human-friendly HTML brief (top rules to act on).
- `results/recommended_thresholds.json` — conservative, auditable threshold adjustments derived from the recommendations (written by the remediation helper).
- `results/per_rule_subopt.json` and `results/per_rule_subopt.csv` — results from per-rule sub-optimization runs that try to repair low-precision rules while holding other thresholds fixed.
- `results/report_single.html` and `results/brief.html` — single-file interactive report and short HTML brief; `brief.pdf` is produced when `wkhtmltopdf` or a headless browser is available.

### Practical usage notes
- The headless script (`scripts/run_full_experiment.py`) will:
  1. compute baseline metrics and save `per_rule_baseline.csv`,
  2. run the optimizer and save `optimizer_history.json`,
  3. write `best_thresholds.json` and `per_rule_optimized.csv`,
  4. automatically run per-rule remediation/sub-optimization for any rules that violate the `min_precision_per_rule` constraint and save `per_rule_subopt.json`/`.csv`.

- The remediation artifacts (`per_rule_recommendations*` and `recommended_thresholds.json`) are intended as **suggestions** — review before applying. A suggested manual apply step in Python:

```python
from pathlib import Path
import json
from aml_opt.sam_rules import SAMRulesEngine

work_dir = Path('results')
with open(work_dir / 'recommended_thresholds.json') as f:
    recommended = json.load(f)

engine = SAMRulesEngine()
# review recommended keys and values
print('Recommended:', recommended)
# To evaluate before applying in production:
engine.thresholds = recommended
masks = engine.evaluate(df)
# run RuleEvaluator on masks to confirm metrics
```

- If you want automatic application, add an approval step in your deployment pipeline to validate and then copy `recommended_thresholds.json` to `best_thresholds.json` (or update production config safely).

---

## Interpreting key visualizations

- Pareto Front (TPR vs FPR): shows trade-offs between detection (TPR) and false alarms (FPR)
- Iteration progression: tracks TPR/FPR over optimization iterations so you can see convergence/stability
- ROC/PR per rule: helps identify rules that contribute most to detection or false positives
- Rule interaction heatmap: shows overlap between rules and potential redundancy

---

## Troubleshooting

- If tests fail during import, ensure the repository root is on `PYTHONPATH` or run tests from repository root. We include a `tests/conftest.py` that inserts project root in sys.path for you.
- CuPy installation errors typically come from CUDA mismatch. If you don't have compatible CUDA, run without CuPy — code will fall back to CPU paths.
- For GP packages (BoTorch/GPyTorch), if not installed the optimizer will use sklearn GaussianProcessRegressor fallback.

---

## Reproducibility & CI

- Tests are implemented with pytest under `tests/` and a basic GitHub Actions workflow is provided (`.github/workflows/python-app.yml`).

---

## Run full experiment (headless)

If you want to run the full 100k transaction experiment headless (no notebook UI), use the provided script:

```bash
python scripts/run_full_experiment.py --n_transactions 100000 --n_customers 20000 --n_init 40 --n_iter 80 --batch 8 --work_dir results
```

The script will save:
- `results/optimizer_history.json`
- `results/best_thresholds.json`
- `results/per_rule_baseline.csv`
- `results/per_rule_optimized.csv` (after best candidate applied)
- `results/report.html` (simple report linking the interactive plots)
- `results/report.pdf` (if `wkhtmltopdf` is installed on your system)

---

## Next steps & extension ideas

- Integrate BoTorch-based multi-objective qEHVI for true multi-objective acquisition on GPU
- Add distributed evaluation and batching for large-scale experiments
- Add a web dashboard (Dash/Streamlit) for investigators to review alerts and tuning recommendations

---

If you want, I can attempt to run the full experiment here — note that the execution environment may not have GPU or LaTeX installed; the recommended approach is to run the script above on your local machine or on a cloud VM with a GPU and sufficient RAM.