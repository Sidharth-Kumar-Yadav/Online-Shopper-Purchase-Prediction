from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[1] / 'data' / 'clean_data.csv'


def load_split():
    df = pd.read_csv(DATA)
    X = df.drop(columns=['Revenue', 'PageValues'])  # PageValues: leakage risk
    y = df['Revenue'].astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)