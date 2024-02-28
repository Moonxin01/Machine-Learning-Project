import os
import pandas as pd
from archive.python_scripts.tmrobased.regressions.utils import evaluate
from sklearn.linear_model import LinearRegression

data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)


X_trn = pd.read_pickle("top/x_train.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")


# OLS with all features
OLS = LinearRegression().fit(X_trn,y_trn)
evaluate(y_trn, OLS.predict(X_trn), insample=True)
evaluate(y_tst, OLS.predict(X_tst))


X_trn = pd.read_pickle("bottom/x_train.pkl")
X_tst = pd.read_pickle("bottom/x_test.pkl")
y_trn = pd.read_pickle("bottom/y_train.pkl")
y_tst = pd.read_pickle("bottom/y_test.pkl")


# OLS with all features
OLS = LinearRegression().fit(X_trn,y_trn)
evaluate(y_trn, OLS.predict(X_trn), insample=True)
evaluate(y_tst, OLS.predict(X_tst))