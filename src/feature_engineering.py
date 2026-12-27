import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT = ['Month', 'VisitorType', 'OperatingSystems', 'Browser', 'Region', 'TrafficType']
SKEWED = ['Administrative', 'Administrative_Duration', 'Informational',
          'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
          'TotalPages', 'TotalDuration', 'AvgProductTime']
OTHER = ['BounceRates', 'ExitRates', 'SpecialDay', 'Weekend']


def add_features(X):
    X = X.copy()
    X['TotalPages'] = X['Administrative'] + X['Informational'] + X['ProductRelated']
    X['TotalDuration'] = (X['Administrative_Duration'] + X['Informational_Duration']
                          + X['ProductRelated_Duration'])
    X['AvgProductTime'] = X['ProductRelated_Duration'] / X['ProductRelated'].clip(lower=1)
    X['Weekend'] = X['Weekend'].astype(int)
    return X


def build_preprocessor():
    log_scale = Pipeline([('log', FunctionTransformer(np.log1p)), ('scale', StandardScaler())])
    columns = ColumnTransformer([
        ('skewed', log_scale, SKEWED),
        ('other', StandardScaler(), OTHER),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
    return Pipeline([('add', FunctionTransformer(add_features)), ('columns', columns)])