import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.predict import load_model, predict


def test_prediction():
    row = {'Administrative': 1, 'Administrative_Duration': 20.0,
           'Informational': 0, 'Informational_Duration': 0.0,
           'ProductRelated': 30, 'ProductRelated_Duration': 1200.0,
           'BounceRates': 0.01, 'ExitRates': 0.03, 'SpecialDay': 0.0,
           'Month': 'Nov', 'OperatingSystems': 2, 'Browser': 2,
           'Region': 1, 'TrafficType': 2,
           'VisitorType': 'Returning_Visitor', 'Weekend': False}
    label, probability = predict(load_model(), row)
    assert label in (0, 1)
    assert 0 <= probability <= 1