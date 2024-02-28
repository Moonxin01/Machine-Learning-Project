import os

import numpy as np
import pandas as pd
from archive.python_scripts.tmrobased.regressions.utils import evaluate
from sklearn.linear_model import HuberRegressor, LinearRegression

data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)



X_trn = pd.read_pickle("top/x_train.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")

features_3 = ['mvel1','bm','mom1m','mom6m','mom12m','mom36m']
OLS_3 = LinearRegression().fit(X_trn[features_3],y_trn)
epsilon = np.max(((y_trn-OLS_3.predict(X_trn[features_3])).quantile(.999),1))
OLS_H_3 = HuberRegressor(epsilon=epsilon).fit(X_trn[features_3],y_trn)

evaluate(y_trn, OLS_H_3.predict(X_trn[features_3]), insample=True)
evaluate(y_tst, OLS_H_3.predict(X_tst[features_3]))

X_trn = pd.read_pickle("bottom/x_train.pkl")
X_tst = pd.read_pickle("bottom/x_test.pkl")
y_trn = pd.read_pickle("bottom/y_train.pkl")
y_tst = pd.read_pickle("bottom/y_test.pkl")

features_3 = ['mvel1','bm','mom1m','mom6m','mom12m','mom36m']
OLS_3 = LinearRegression().fit(X_trn[features_3],y_trn)
epsilon = np.max(((y_trn-OLS_3.predict(X_trn[features_3])).quantile(.999),1))
OLS_H_3 = HuberRegressor(epsilon=epsilon).fit(X_trn[features_3],y_trn)

evaluate(y_trn, OLS_H_3.predict(X_trn[features_3]), insample=True)
evaluate(y_tst, OLS_H_3.predict(X_tst[features_3]))