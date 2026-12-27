from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    return joblib.load(ROOT / 'models' / 'model.joblib')


def predict(model, row):
    data = pd.DataFrame([row])
    label = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0, 1])
    return label, probability