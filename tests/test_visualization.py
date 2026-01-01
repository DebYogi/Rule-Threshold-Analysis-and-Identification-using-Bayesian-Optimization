import pytest
import random
from aml_opt.visualization import VisualizationDashboard


def make_history(n=100):
    history = []
    for i in range(n):
        candidate = {
            'rule1_amount': random.uniform(1000, 100000),
            'rule2_count': random.randint(1, 10),
            'rule8_velocity': random.uniform(100, 20000)
        }
        history.append({'candidate': candidate, 'TPR': random.random(), 'FPR': random.random() * 0.1})
    return history


def test_sensitivity_continuous():
    viz = VisualizationDashboard()
    H = make_history(200)
    fig = viz.sensitivity_heatmap(H, 'rule8_velocity')
    assert fig is not None


def test_sensitivity_discrete():
    viz = VisualizationDashboard()
    H = make_history(200)
    # coerce to few unique vals
    for h in H:
        h['candidate']['rule2_count'] = random.choice([1,2,3,4])
    fig = viz.sensitivity_heatmap(H, 'rule2_count')
    assert fig is not None
