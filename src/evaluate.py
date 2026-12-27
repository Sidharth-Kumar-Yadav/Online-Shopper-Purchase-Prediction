from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from src.data_preprocessing import load_split
from src.predict import load_model

X_train, X_test, y_train, y_test = load_split()
model = load_model()
pred = model.predict(X_test)
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
print('ROC-AUC:', roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))