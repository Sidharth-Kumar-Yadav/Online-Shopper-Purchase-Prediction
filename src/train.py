import joblib
from sklearn.base import clone
from src.data_preprocessing import load_split
from src.predict import ROOT, load_model

X_train, X_test, y_train, y_test = load_split()
model = clone(load_model())  # same tuned settings
model.fit(X_train, y_train)
joblib.dump(model, ROOT / 'models' / 'model.joblib')
print('Model trained and saved')